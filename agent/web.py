"""web.py — 시연 화면: python -m agent.main --live --web → 브라우저로 http://<jetson>:8000

한 화면에 카메라(관절 표시), 지금 규칙·경보 단계, 센서 값, LED·부저, 보호자 알림, 로그, 명령 입력.
표준 라이브러리 http.server 만 쓴다 (설치 없음). 카메라 영상은 detector.annotated() 를 MJPEG 로.
에이전트 루프는 그대로 한 스레드에서 돌고, 웹은 읽기 + 명령 큐에 넣기만 한다.
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent.validate import POLICY
from tools.check_policy import match_rule, rule_level

RULE_KO = {
    "fall_unresponsive": "쓰러짐 · 응답 없음", "fall_acked": "쓰러짐 · 괜찮다고 응답", "fall_check": "쓰러짐 · 확인 중",
    "fall_wait": "쓰러짐 감지", "fall_recovered": "다시 일어남", "dark_noise": "어두운 곳 큰 소리",
    "night_walk": "밤에 걷는 중", "normal": "평소",
}
LED_KO = {"off": "LED 끔", "on": "LED 켜기", "blink_slow": "LED 천천히 깜빡", "blink_fast": "LED 빠르게 깜빡"}
BUZZ_KO = {"off": "부저 끔", "short": "부저 확인음", "siren": "부저 사이렌"}
CMD_KO = {"alarm_off": "경보를 껐습니다 (LED·부저 끔, 보호자에게 해제 알림).",
          "buzzer_off": "부저를 껐습니다.", "led_off": "불을 껐습니다."}
FS_KO = {"none": "없음", "fallen": "쓰러짐", "recovered": "일어남"}


def reason_ko(reason: str) -> str:
    return RULE_KO.get(reason, "경보 해제" if reason == "alarm_cleared" else reason)


def pretty_call(name: str, args: dict) -> str:
    if name == "set_led":
        return LED_KO.get(args.get("mode"), f"LED {args.get('mode')}")
    if name == "sound_buzzer":
        return BUZZ_KO.get(args.get("pattern"), f"부저 {args.get('pattern')}")
    if name == "notify":
        return f"보호자 알림: {reason_ko(args.get('reason', ''))}"
    if name == "get_scene":
        return "지금 상황 확인"
    return f"{name} {args}"


def pretty_log(line: str) -> str | None:
    """에이전트 로그 한 줄 → 시연 화면용 한 줄. 명령·답·보고·알림 중복 줄은 None(숨김).
    원래 줄은 터미널에 그대로 남는다."""
    t, _, msg = line.partition(" ")
    if msg.startswith(("[명령]", "[답", "보고 ", "[알림 ")):
        return None                       # 명령·답은 명령 칸, 알림은 보호자 알림 칸에 나옴
    if msg.startswith("실행 "):
        name, _, raw = msg[3:].partition(" ")
        try:
            args = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            return line
        return f"{t} {pretty_call(name, args)}"
    if msg.startswith("LLM 실패"):
        return f"{t} LLM 응답 없음 → 정책대로 실행"
    if msg.startswith("막음 "):
        return f"{t} 실행 안 함: {msg.rpartition(' — ')[2]}"
    return line


def pretty_answer(text: str) -> str:
    """정책 대체 경로의 '[id] 정책대로 처리했습니다 (...)' 같은 답을 사람이 읽는 말로."""
    if m := re.match(r"\[status\] 낙상 (\w+), (.*)", text):
        return f"지금 상태: 낙상 {FS_KO.get(m[1], m[1])}, {m[2]}"
    if (m := re.match(r"\[(\w+)\]", text)) and m[1] in CMD_KO:
        return CMD_KO[m[1]]
    return text


class Dashboard:
    def __init__(self, agent, camera=None):
        self.agent, self.camera = agent, camera
        self.logs: deque[str] = deque(maxlen=200)
        self.alerts: deque[dict] = deque(maxlen=50)
        self.chat: deque[dict] = deque(maxlen=40)    # 명령 칸: 보낸 말과 답을 짝지어 보여 줌
        self.cmds: queue.Queue[str] = queue.Queue()

    # ---- 에이전트 쪽에서 부름 ----
    def log(self, line: str) -> None:
        if (line := pretty_log(line)) and (not self.logs or self.logs[-1].partition(" ")[2] != line.partition(" ")[2]):
            self.logs.append(line)

    def alert(self, reason: str, level: str) -> None:
        self.alerts.append({"t": time.strftime("%H:%M:%S"), "reason": reason, "level": level,
                            "text": reason_ko(reason)})

    def heard(self, text: str, who: str) -> None:
        """다른 경로(보호자 폰·키보드)로 들어온 말도 명령 칸에 보이게."""
        self.chat.append({"t": time.strftime("%H:%M:%S"), "who": who, "text": text})

    def answer(self, text: str) -> None:
        self.chat.append({"t": time.strftime("%H:%M:%S"), "who": "답", "text": pretty_answer(text)})

    def pull(self) -> list[str]:
        out = []
        while not self.cmds.empty():
            out.append(self.cmds.get_nowait())
        return out

    # ---- 웹 쪽에서 부름 ----
    def state(self) -> dict:
        a = self.agent
        scene = getattr(a.scenes, "last", None)
        rule = match_rule(scene, POLICY) if scene else None
        return {
            "scene": scene,
            "rule": rule["id"] if rule else None,
            "rule_ko": RULE_KO.get(rule["id"], "") if rule else "장면 없음",
            "level": rule_level(rule, POLICY) if rule else "none",
            "latched": a.latched, "led": a.led, "buzz": a.buzz,
            "camera": self.camera is not None,
            "alerts": list(self.alerts)[::-1], "logs": list(self.logs)[-60:], "chat": list(self.chat),
        }

    def serve(self, port: int = 8000) -> ThreadingHTTPServer:
        dash = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):            # 요청마다 찍히는 줄 끄기
                pass

            def _send(self, code, body: bytes, ctype: str):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/":
                    self._send(200, PAGE.encode(), "text/html; charset=utf-8")
                elif self.path == "/state":
                    self._send(200, json.dumps(dash.state(), ensure_ascii=False).encode(), "application/json")
                elif self.path == "/video" and dash.camera is not None:
                    self._video()
                else:
                    self._send(404, b"not found", "text/plain")

            def do_POST(self):
                if self.path != "/command":
                    return self._send(404, b"not found", "text/plain")
                n = int(self.headers.get("Content-Length") or 0)
                text = self.rfile.read(min(n, 500)).decode("utf-8", "replace").strip()
                if text:
                    dash.heard(text, "화면")     # 답을 기다리는 동안에도 보낸 말이 바로 보이게
                    dash.cmds.put(text)
                self._send(204, b"", "text/plain")

            def _video(self):
                import cv2
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        img = dash.camera.annotated()
                        if img is not None:
                            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
                            if ok:
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError):
                    pass                          # 브라우저 탭 닫힘

        srv = ThreadingHTTPServer(("0.0.0.0", port), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True, name="web").start()
        return srv


PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>낙상 돌봄</title>
<style>
:root{--bg:#0f1419;--card:#1a2129;--line:#2b3540;--fg:#e6edf3;--mut:#8b98a5;
 --none:#2f3b47;--info:#1f6feb;--warning:#d29922;--emergency:#da3633;--ok:#2ea043}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
 font:15px/1.45 "Apple SD Gothic Neo","Noto Sans KR",system-ui,sans-serif}
header{display:flex;align-items:center;gap:12px;padding:14px 22px;border-bottom:1px solid var(--line)}
header h1{font-size:19px;margin:0}header .clock{margin-left:auto;color:var(--mut);font-variant-numeric:tabular-nums}
main{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:16px;padding:16px 22px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.card h2{font-size:13px;color:var(--mut);font-weight:600;margin:0 0 10px;letter-spacing:.02em}
#cam{width:100%;aspect-ratio:16/9;background:#000;border-radius:8px;display:flex;align-items:center;
 justify-content:center;color:var(--mut);overflow:hidden}#cam img{width:100%;height:100%;object-fit:contain}
#status{border-radius:12px;padding:18px 20px;color:#fff;transition:background .3s}
#status .big{font-size:30px;font-weight:800}#status .sub{opacity:.85;margin-top:4px}
#status.emergency{animation:blink 1s infinite}@keyframes blink{50%{filter:brightness(1.35)}}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.tile{background:#11171d;border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.tile .k{font-size:12px;color:var(--mut)}.tile .v{font-size:17px;font-weight:700;margin-top:2px}
.on{color:#ffd33d}.bad{color:#ff7b72}.good{color:#56d364}
.dev{display:flex;gap:10px}.dev .tile{flex:1;text-align:center}.dev .v{font-size:20px}
ul{list-style:none;margin:0;padding:0;max-height:210px;overflow:auto}
li{padding:6px 0;border-bottom:1px solid var(--line);display:flex;gap:8px;align-items:baseline}
.tag{font-size:11px;padding:1px 7px;border-radius:99px;color:#fff;white-space:nowrap}
.t{color:var(--mut);font-variant-numeric:tabular-nums;font-size:13px}
#logs{font:12.5px/1.5 ui-monospace,Menlo,monospace;color:#c9d1d9;max-height:230px;overflow:auto;white-space:pre-wrap}
form{display:flex;gap:8px;margin-top:10px}input{flex:1;background:#0d1117;color:var(--fg);border:1px solid var(--line);
 border-radius:8px;padding:9px 11px;font:inherit}button{background:#238636;color:#fff;border:0;border-radius:8px;
 padding:9px 14px;font:inherit;font-weight:600;cursor:pointer}.quick{display:flex;gap:6px;flex-wrap:wrap}
.quick button{background:#30363d;font-weight:500;padding:6px 11px}
#chat{display:flex;flex-direction:column;gap:6px;max-height:260px;min-height:60px;overflow:auto;margin-bottom:10px}
.msg{max-width:85%;padding:7px 11px;border-radius:12px;line-height:1.4}.msg .w{font-size:11px;color:var(--mut);margin-bottom:2px}
.msg.q{align-self:flex-end;background:#1f6feb33;border:1px solid #1f6feb66}.msg.a{align-self:flex-start;background:#11171d;border:1px solid var(--line)}
.msg.wait{color:var(--mut);font-style:italic}.empty{color:var(--mut);font-size:13px}.col{display:flex;flex-direction:column;gap:16px}
@media(max-width:900px){main{grid-template-columns:1fr}}
</style></head><body>
<header><h1>1인 가구 어르신 낙상 돌봄</h1><span class="clock" id="clock"></span></header>
<main>
 <div class="col">
  <div class="card"><h2>카메라 (관절 · 자세)</h2><div id="cam">카메라 없이 실행 중</div></div>
  <div class="card"><h2>명령 (보호자 · 사용자 말)</h2>
   <div id="chat"><div class="empty">버튼을 누르거나 말을 적어 보내면 여기에 답이 나옵니다.</div></div>
   <div class="quick"><button data-q="경보 꺼줘">경보 꺼줘</button><button data-q="지금 어때?">지금 어때?</button>
    <button data-q="부저만 꺼">부저만 꺼</button><button data-q="불 꺼">불 꺼</button></div>
   <form id="f"><input id="q" placeholder="예: 괜찮대 경보 멈춰" autocomplete="off"><button>보내기</button></form></div>
  <div class="card"><h2>처리 기록</h2><div id="logs"></div></div>
 </div>
 <div class="col">
  <div id="status" class="none"><div class="big" id="rule">-</div><div class="sub" id="sub"></div></div>
  <div class="card"><h2>현관 장치 (Arduino)</h2><div class="dev">
   <div class="tile"><div class="k">LED</div><div class="v" id="led">-</div></div>
   <div class="tile"><div class="k">부저</div><div class="v" id="buzz">-</div></div>
   <div class="tile"><div class="k">걸린 경보</div><div class="v" id="latched">-</div></div></div></div>
  <div class="card"><h2>센서</h2><div class="grid" id="tiles"></div></div>
  <div class="card"><h2>보호자 알림 (MQTT)</h2><ul id="alerts"><li class="t">아직 없음</li></ul></div>
 </div>
</main>
<script>
const C={none:"var(--none)",info:"var(--info)",warning:"var(--warning)",emergency:"var(--emergency)"};
const LV={none:"평소",info:"알림",warning:"주의",emergency:"위급"};
const $=id=>document.getElementById(id);
const DEV={off:"꺼짐",on:"켜짐",blink_slow:"천천히 깜빡",blink_fast:"빠르게 깜빡",short:"확인음",siren:"사이렌"};
const FS={none:"없음",fallen:"쓰러짐",recovered:"일어남"},PO={none:"-",standing:"서 있음",sitting:"앉음",lying:"누움"};
function tile(k,v,c){return `<div class="tile"><div class="k">${k}</div><div class="v ${c||""}">${v}</div></div>`}
function yn(b,y,n,bad){return [b?y:n,b?(bad?"bad":"on"):""]}
let camShown=false;
async function tick(){
 $("clock").textContent=new Date().toLocaleTimeString("ko-KR");
 let s; try{s=await (await fetch("/state")).json()}catch(e){$("sub").textContent="에이전트 연결 끊김";return}
 if(s.camera&&!camShown){$("cam").innerHTML='<img src="/video">';camShown=true}
 $("status").className=s.level;$("status").style.background=C[s.level];
 $("rule").textContent=s.rule_ko;const sc=s.scene;
 $("sub").textContent=`단계: ${LV[s.level]}`+(sc&&sc.fall_state==="fallen"?` · 쓰러진 지 ${sc.lying_s.toFixed(1)}초`:"");
 $("led").textContent=DEV[s.led]||s.led;$("led").className="v "+(s.led!=="off"?"on":"");
 $("buzz").textContent=DEV[s.buzz]||s.buzz;$("buzz").className="v "+(s.buzz==="siren"?"bad":s.buzz!=="off"?"on":"");
 $("latched").textContent=LV[s.latched];
 if(sc){const t=[];
  t.push(tile("사람",sc.people+"명"));t.push(tile("자세",PO[sc.posture]));t.push(tile("낙상",FS[sc.fall_state],sc.fall_state==="fallen"?"bad":""));
  t.push(tile("허리 센서",sc.wearable_ok?"연결":"끊김",sc.wearable_ok?"good":"bad"));t.push(tile("허리 누움",...yn(sc.imu_lying,"누움","아님",true)));
  t.push(tile("응답(흔들기)",sc.ack?"괜찮음":"-",sc.ack?"good":""));t.push(tile("충격",...yn(sc.impact,"감지","-",true)));
  t.push(tile("조도",`${sc.light} ${sc.is_dark?"어두움":"밝음"}`,sc.is_dark?"on":""));t.push(tile("소리",...yn(sc.loud,"큼","-")));
  $("tiles").innerHTML=t.join("")}
 if(s.alerts.length)$("alerts").innerHTML=s.alerts.map(a=>`<li><span class="t">${a.t}</span><span class="tag" style="background:${C[a.level]}">${LV[a.level]}</span>${a.text}</li>`).join("");
 renderChat(s.chat);
 const L=$("logs"),atEnd=L.scrollTop+L.clientHeight>=L.scrollHeight-5;L.textContent=s.logs.join("\\n");if(atEnd)L.scrollTop=L.scrollHeight;
}
let chatN=-1,waiting=false;
const esc=t=>t.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function renderChat(ch){
 const last=ch[ch.length-1];waiting=!!last&&last.who!=="답";
 const key=ch.length+(waiting?"w":"");if(key===chatN)return;chatN=key;
 if(!ch.length)return;
 const h=ch.map(m=>m.who==="답"?`<div class="msg a"><div class="w">${m.t} 답</div>${esc(m.text)}</div>`
  :`<div class="msg q"><div class="w">${m.t} ${m.who}</div>${esc(m.text)}</div>`);
 if(waiting)h.push('<div class="msg a wait">처리 중…</div>');
 const C2=$("chat");C2.innerHTML=h.join("");C2.scrollTop=C2.scrollHeight;
}
async function send(q){if(!q)return;await fetch("/command",{method:"POST",body:q});tick()}
$("f").onsubmit=e=>{e.preventDefault();send($("q").value.trim());$("q").value=""};
document.querySelectorAll("[data-q]").forEach(b=>b.onclick=()=>send(b.dataset.q));
setInterval(tick,500);tick();
</script></body></html>"""
