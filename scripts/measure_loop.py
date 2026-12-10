"""measure_loop.py — 조각 14: 넘어짐 → 확인 부저까지 구간별 지연, 메모리·전력 (Jetson, 저장소 맨 위 폴더에서).

  sudo nvpmodel -m 0 && sudo jetson_clocks           # 측정 전 전력 모드·클럭 고정
  scripts/start_server.sh                            # LLM 서버
  python3 scripts/measure_loop.py                    # Arduino 자동 포트, Nano 는 fallcare.json 이름, 20회
  python3 scripts/measure_loop.py --fake-arduino --imu-name ""     # 장비 없이 (LLM만)

재는 것 (각 n회, 평균·p95)
  이벤트 처리 : 실제 Agent.handle_event 를 규칙별 장면으로 → LLM 요청 수·시간, Serial 시간, 시작 → 부저 ACK 까지
               (LLM 이 꺼져 있거나 막히면 정책 대체 경로가 돈 횟수도 셈)
  Serial 왕복 : LED 명령 → ACK
  규칙        : 장면 결합(Fuser.step) + match_rule
  BLE 수신    : Nano 패킷 간격·손실 (--ble-seconds 동안)
  메모리·전력 : tegrastats 가 있으면 측정 동안 RAM·VDD_IN 평균·최대
  카메라·pose 는 조각 5 vision/bench_pose.py 가 잰다 (CSI 캡처·전처리·모델·후처리)

넘어짐 → 확인 부저 = 카메라 감지(프레임 + pose + 누움 확정) + 정책 대기(lying_short_s 3초) + 이벤트 처리(여기서 잰 값)
결과: 표 출력 + --out JSON. docs/results.md 에 옮긴다 (Wi-Fi 상태도 같이 기록됨).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.main import TOOLS, Agent  # noqa: E402
from agent.scene import Fuser  # noqa: E402
from agent.validate import POLICY  # noqa: E402
from llm.fc_eval import Client  # noqa: E402
from llm.make_train_data import scene_for_rule  # noqa: E402
from tools.check_policy import match_rule  # noqa: E402

RULES = ["fall_check", "fall_unresponsive", "fall_acked", "dark_noise"]


def stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0, "mean": None, "p95": None}
    s = sorted(xs)
    return {"n": len(s), "mean": round(statistics.fmean(s), 1), "p95": round(s[int(0.95 * (len(s) - 1))], 1)}


class TimedLLM:
    def __init__(self, llm):
        self.llm, self.ms, self.n = llm, 0.0, 0

    def ask(self, messages):
        t = time.perf_counter()
        try:
            return self.llm.ask(messages)
        finally:
            self.ms += (time.perf_counter() - t) * 1e3
            self.n += 1


class TimedArduino:
    """set_led·sound_buzzer 시간과 부저 ACK 시각을 잰다."""

    def __init__(self, ard):
        self.ard, self.ms, self.buzz_at = ard, 0.0, None

    def _t(self, fn, arg):
        t = time.perf_counter()
        out = fn(arg)
        self.ms += (time.perf_counter() - t) * 1e3
        return out

    def set_led(self, mode):
        return self._t(self.ard.set_led, mode)

    def sound_buzzer(self, pattern):
        out = self._t(self.ard.sound_buzzer, pattern)
        self.buzz_at = time.perf_counter()
        return out


def measure_events(llm, arduino, rules=RULES, n=20, warmup=1) -> dict:
    rng, out = random.Random(0), {}
    for rid in rules:
        rows = {"total_ms": [], "to_buzzer_ms": [], "llm_ms": [], "llm_requests": [], "serial_ms": []}
        fallback = 0
        for i in range(warmup + n):
            tl, ta = TimedLLM(llm), TimedArduino(arduino)
            agent = Agent(tl, ta, scenes=None, notify=lambda r, lv: None, log=lambda s: None)
            scene = scene_for_rule(rng, POLICY, rid)
            t0 = time.perf_counter()
            text = agent.handle_event(scene)
            t1 = time.perf_counter()
            if i < warmup:
                continue
            rows["total_ms"].append((t1 - t0) * 1e3)
            if ta.buzz_at:
                rows["to_buzzer_ms"].append((ta.buzz_at - t0) * 1e3)
            rows["llm_ms"].append(tl.ms)
            rows["llm_requests"].append(tl.n)
            rows["serial_ms"].append(ta.ms)
            fallback += text.startswith(f"[{rid}]")      # 정책 대체 경로 (LLM 꺼짐·막힘·중간에 멈춤)
        out[rid] = {k: stats(v) for k, v in rows.items()} | {"policy_fallback": fallback}
    return out


def measure_serial(arduino, n=20) -> dict:
    xs = []
    for i in range(n):
        t = time.perf_counter()
        arduino.set_led("on" if i % 2 == 0 else "off")
        xs.append((time.perf_counter() - t) * 1e3)
    arduino.set_led("off")
    return stats(xs)


def measure_rule(n=2000) -> dict:
    f, env = Fuser(), {"light": 800, "is_dark": False, "loud": False}
    cam = {"people": 1, "posture": "lying", "fell": True, "conf": 0.9, "lying_s": 0.0}
    imu = {"impact": True, "imu_lying": True, "ack": False, "wearable_ok": True}
    xs = []
    for i in range(n):
        t = time.perf_counter()
        match_rule(f.step(i * 0.5, cam, imu, env), POLICY)
        xs.append((time.perf_counter() - t) * 1e3)
        cam["fell"] = False
    return {"mean": round(statistics.fmean(xs), 3), "p95": round(sorted(xs)[int(0.95 * (n - 1))], 3), "n": n}


def measure_ble(addr, name, seconds) -> dict:
    from agent import ble_imu_link

    times: list[float] = []

    class Rec(ble_imu_link.ImuState):
        def feed(self, seq, accel, gyro, t):
            times.append(t)
            super().feed(seq, accel, gyro, t)

    st = Rec()
    ble_imu_link.start_thread(addr, name, 0.0, st)
    deadline = time.monotonic() + seconds + 15         # 연결까지 최대 15초 더 기다림
    while time.monotonic() < deadline and (not times or times[-1] - times[0] < seconds):
        time.sleep(0.2)
    gaps = [(b - a) * 1e3 for a, b in zip(times, times[1:])]
    return {"packets": len(times), "lost": st.lost, "interval_ms": stats(gaps),
            "rate_hz": round(len(gaps) / (times[-1] - times[0]), 1) if len(times) > 1 else 0.0}


class Tegrastats:
    """tegrastats 가 있으면 측정 동안 RAM·VDD_IN 을 모은다 (Jetson 전용, 없으면 아무것도 안 함)."""

    def __init__(self):
        self.ram, self.power, self.p = [], [], None
        if shutil.which("tegrastats"):
            self.p = subprocess.Popen(["tegrastats", "--interval", "500"], stdout=subprocess.PIPE, text=True)
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            if m := re.search(r"RAM (\d+)/(\d+)MB", line):
                self.ram.append(int(m[1]))
            if m := re.search(r"VDD_IN (\d+)mW", line):
                self.power.append(int(m[1]))

    def stop(self) -> dict | None:
        if not self.p:
            return None
        self.p.terminate()
        mx = lambda xs: max(xs) if xs else None
        return {"ram_mb": {"mean": round(statistics.fmean(self.ram)) if self.ram else None, "max": mx(self.ram)},
                "vdd_in_mw": {"mean": round(statistics.fmean(self.power)) if self.power else None, "max": mx(self.power)}}


def wifi_state() -> str:
    try:
        return subprocess.run(["nmcli", "radio", "wifi"], capture_output=True, text=True, timeout=3).stdout.strip() or "?"
    except (OSError, subprocess.SubprocessError):
        return "알 수 없음 (nmcli 없음)"


def print_report(r: dict) -> None:
    f = lambda s: "-" if s["mean"] is None else f"{s['mean']} / {s['p95']}"
    print(f"\n측정 {r['date']} · Wi-Fi {r['wifi']} · LLM {r['url']} · 각 {r['n']}회 (평균 / p95, ms)")
    print("\n| 규칙 | 시작 → 부저 ACK | 이벤트 전체 | LLM | LLM 요청 수 | Serial | 정책 대체 |")
    print("|---|---|---|---|---|---|---|")
    for rid, e in r["events"].items():
        print(f"| {rid} | {f(e['to_buzzer_ms'])} | {f(e['total_ms'])} | {f(e['llm_ms'])} | "
              f"{e['llm_requests']['mean']} | {f(e['serial_ms'])} | {e['policy_fallback']}/{r['n']} |")
    print(f"\nSerial 왕복(LED → ACK): {f(r['serial'])}   규칙(장면 결합 + match_rule): {r['rule']['mean']} / {r['rule']['p95']}")
    if r.get("ble"):
        b = r["ble"]
        print(f"BLE: {b['packets']}개, 손실 {b['lost']}, {b['rate_hz']} Hz, 간격 {f(b['interval_ms'])}")
    if r.get("tegrastats"):
        t = r["tegrastats"]
        print(f"메모리 RAM {t['ram_mb']['mean']} MB (최대 {t['ram_mb']['max']}), 전력 VDD_IN {t['vdd_in_mw']['mean']} mW (최대 {t['vdd_in_mw']['max']})")
    print(f"\n넘어짐 → 확인 부저 ≈ 카메라 감지(bench_pose + 누움 확정) + 정책 대기 {POLICY['scene_thresholds']['lying_short_s']}초 + 위 fall_check 의 '시작 → 부저 ACK'")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cfg_path = ROOT / "fallcare.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--rules", nargs="+", default=RULES)
    ap.add_argument("--port")
    ap.add_argument("--fake-arduino", action="store_true")
    ap.add_argument("--imu-addr")
    ap.add_argument("--imu-name", default=cfg.get("imu_name"), help='빼려면 --imu-name ""')
    ap.add_argument("--ble-seconds", type=float, default=20)
    ap.add_argument("--out", default="results_loop.json")
    a = ap.parse_args(argv)

    from agent.serial_link import Arduino, FakeArduino
    arduino = FakeArduino() if a.fake_arduino else Arduino(a.port)
    teg = Tegrastats()
    r = {"date": time.strftime("%Y-%m-%d %H:%M"), "wifi": wifi_state(), "url": a.url, "n": a.n,
         "arduino": "fake" if a.fake_arduino else "real"}
    print("이벤트 처리 측정 중 ...")
    r["events"] = measure_events(Client(a.url, timeout=30, tools=TOOLS), arduino, a.rules, a.n)
    r["serial"] = measure_serial(arduino, a.n)
    r["rule"] = measure_rule()
    if a.imu_addr or a.imu_name:
        print(f"BLE 수신 {a.ble_seconds:.0f}초 측정 중 ({a.imu_addr or a.imu_name}) ...")
        r["ble"] = measure_ble(a.imu_addr, a.imu_name, a.ble_seconds)
    r["tegrastats"] = teg.stop()
    print_report(r)
    Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n저장: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
