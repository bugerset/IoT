"""serial_link.py — 조각 2: Jetson ↔ Arduino Uno (firmware/home/home.ino).

도구 set_led(mode) · sound_buzzer(pattern)를 Serial 명령으로 보내고, 장면 필드 light · is_dark · loud를 읽는다.
강의 fc_c의 Arduino · FakeArduino 구조 그대로: 실물은 pyserial, 가짜는 펌웨어 응답을 흉내 내 보드 없이 테스트한다.

  python -m agent.serial_link BUZZ SIREN          # 명령 한 줄 보내고 응답 출력 (-> BUZZ SIREN / <- ACK BUZZ SIREN)
  python -m agent.serial_link --watch             # 0.5초마다 light · is_dark · loud (시연 장소에서 dark_below 정할 때)
  python -m agent.serial_link --fake LED ON       # 보드 없이

조도: 강의 light_filter.py처럼 최근 LIGHT_WINDOW개 이동평균. is_dark는 평균 < dark_below(alarm_policy.json)이면
      true, dark_below + DARK_MARGIN 이상으로 올라와야 false (경계에서 무드등이 깜빡이지 않게 hysteresis).
소리: 펌웨어가 마지막 READ 이후 한 번이라도 큰 소리였으면 loud=1을 주고 지운다 → READ 사이의 "쿵"을 놓치지 않음.
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLICY = json.loads((ROOT / "tools" / "alarm_policy.json").read_text(encoding="utf-8"))

LED_MODES = {"off": "OFF", "on": "ON", "blink_slow": "BLINK_SLOW", "blink_fast": "BLINK_FAST"}
BUZZ_PATTERNS = {"off": "OFF", "short": "SHORT", "siren": "SIREN"}

DARK_BELOW = POLICY["scene_thresholds"]["dark_below"]
DARK_MARGIN = 20      # 실측 후 조정: 형광등 깜빡임·그림자 폭보다 크게
LIGHT_WINDOW = 5      # READ 주기 0.5초 기준 약 2.5초 평균


def find_port() -> str:
    # 허리 Nano 33 BLE도 USB로 꽂으면 /dev/ttyACM0을 먼저 차지한다 → Uno가 아닌 것으로 알려진 보드는 뺀다
    from serial.tools import list_ports
    nano = {p.device for p in list_ports.comports() if "Nano 33" in f"{p.description} {p.product}"}
    ports = [p for p in sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*") + glob.glob("/dev/cu.usbmodem*"))
             if p not in nano]
    if not ports:
        raise FileNotFoundError("Arduino 포트를 찾지 못함 (USB 연결, dialout 그룹 확인)")
    return ports[0]


class LightFilter:
    def __init__(self, dark_below: int = DARK_BELOW, margin: int = DARK_MARGIN, window: int = LIGHT_WINDOW):
        self.buf: deque[int] = deque(maxlen=window)
        self.dark_below, self.margin = dark_below, margin
        self.is_dark = False

    def feed(self, raw: int) -> int:
        self.buf.append(raw)
        avg = round(sum(self.buf) / len(self.buf))
        if self.is_dark:
            self.is_dark = avg < self.dark_below + self.margin
        else:
            self.is_dark = avg < self.dark_below
        return avg


class Arduino:
    """실물 Uno. ser를 넘기면 그걸 쓴다 (테스트용)."""

    REPLY_PREFIX = ("ACK", "ERR", "{")

    def __init__(self, port: str | None = None, baud: int = 9600, ser=None):
        if ser is None:
            import serial  # 실물에서만 필요

            ser = serial.Serial(port or find_port(), baud, timeout=1.0)
            time.sleep(2)               # 포트를 열면 DTR로 리셋됨 → READY까지 대기
            ser.reset_input_buffer()    # READY는 버림
        self.ser = ser
        self.light = LightFilter()

    def _send(self, line: str) -> str:
        """한 줄 보내고 응답(ACK/ERR/JSON)을 받는다. 그 밖의 줄(READY 등)은 건너뜀 (13주차 줄 밀림 문제)."""
        self.ser.write((line + "\n").encode())
        for _ in range(3):              # readline timeout 1초 × 3 → 최악 3초
            reply = self.ser.readline().decode(errors="ignore").strip()
            if reply.startswith(self.REPLY_PREFIX):
                return reply
        raise TimeoutError(f"응답 없음: {line}")

    def _command(self, line: str) -> str:
        reply = self._send(line)
        if reply != f"ACK {line}":
            raise RuntimeError(f"{line} -> {reply}")
        return reply

    def set_led(self, mode: str) -> str:
        if mode not in LED_MODES:
            raise ValueError(f"LED 모드 아님: {mode}")
        return self._command(f"LED {LED_MODES[mode]}")

    def sound_buzzer(self, pattern: str) -> str:
        if pattern not in BUZZ_PATTERNS:
            raise ValueError(f"부저 패턴 아님: {pattern}")
        return self._command(f"BUZZ {BUZZ_PATTERNS[pattern]}")

    def read(self) -> dict:
        """장면 필드 light · is_dark · loud."""
        reply = self._send("READ")
        try:
            d = json.loads(reply)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"READ -> {reply}") from e
        light = self.light.feed(int(d["light"]))
        return {"light": light, "is_dark": self.light.is_dark, "loud": bool(d["loud"])}


class FakeArduino(Arduino):
    """home.ino 응답을 흉내 낸다. raw_light를 바꾸고 clap()으로 큰 소리를 낸다."""

    def __init__(self, raw_light: int = 600):
        self.light = LightFilter()
        self.raw_light = raw_light
        self.loud_latched = False
        self.led, self.buzz = "OFF", "OFF"
        self.sent: list[str] = []

    def clap(self) -> None:
        self.loud_latched = True

    def _send(self, line: str) -> str:
        self.sent.append(line)
        cmd, _, arg = line.partition(" ")
        if cmd == "LED" and arg in LED_MODES.values():
            self.led = arg
        elif cmd == "BUZZ" and arg in BUZZ_PATTERNS.values():
            self.buzz = arg
        elif line == "READ":
            reply = json.dumps({"light": self.raw_light, "loud": int(self.loud_latched)}, separators=(",", ":"))
            self.loud_latched = False
            return reply
        else:
            return f"ERR {line}"
        return f"ACK {line}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="*", help="보낼 명령 (예: BUZZ SIREN)")
    ap.add_argument("--port")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()

    ard = FakeArduino() if args.fake else Arduino(args.port)
    if args.command:
        line = " ".join(args.command)
        print(f"-> {line}\n<- {ard._send(line)}")
    if args.watch:
        try:
            while True:
                print(ard.read())
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
