"""web.py — 시연 화면: python -m agent.main --live --web → 브라우저로 http://<jetson>:8000

한 화면에 맨 위 상태 띠(경보 단계 색·다음 단계까지 남은 시간), 카메라(관절 표시), 센서 3묶음,
보호자 알림, 사건 기록, 명령 대화. 평소 값은 회색, 이상한 값만 색 (ISA-101 고성능 HMI 방식).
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
        self.stopped = threading.Event()             # 화면의 "시연 중지" → main 의 run_live 가 멈춤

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
            "short_s": POLICY["scene_thresholds"]["lying_short_s"], "long_s": POLICY["scene_thresholds"]["lying_long_s"],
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
                if self.path == "/stop":
                    dash.stopped.set()
                    return self._send(204, b"", "text/plain")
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
:root{--bg:#e8ebef;--card:#fff;--line:#d5dbe1;--fg:#1f2328;--mut:#6b7580;--soft:#f4f6f8;
 --normal:#3b4450;--info:#0b6bcb;--warn:#c76a00;--emer:#d1242f;--ok:#1a7f37}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
 font:16px/1.45 "Apple SD Gothic Neo","Noto Sans KR",system-ui,sans-serif}
header{display:flex;flex-wrap:wrap;align-items:center;gap:10px 14px;padding:12px 24px;background:#fff;border-bottom:1px solid var(--line)}
header h1{font-size:19px;margin:0;font-weight:800;white-space:nowrap}
.pill{white-space:nowrap;font-size:13px;padding:3px 10px;border-radius:99px;background:var(--soft);color:var(--mut);border:1px solid var(--line)}
.pill.ok::before{content:"●";color:var(--ok);margin-right:5px}.pill.bad{color:var(--emer);border-color:#f3c1c4;background:#fff0f1}
.pill.bad::before{content:"●";margin-right:5px}#stop{background:#fff;border:1px solid var(--line);color:var(--mut);font-weight:600;padding:6px 12px}
.clock{margin-left:auto;color:var(--mut);font-variant-numeric:tabular-nums;font-size:15px}
main{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:16px;padding:16px 24px}
.card{background:var(--card);border-radius:14px;padding:16px 18px;box-shadow:0 1px 2px #0001}
.card h2{font-size:14px;color:var(--mut);font-weight:700;margin:0 0 10px}
/* 상태 띠 */
#hero{grid-column:1/-1;border-radius:16px;color:#fff;padding:18px 26px 20px;background:var(--normal);transition:background .3s}
#hero.emergency{animation:blink 1s infinite}@keyframes blink{50%{filter:brightness(1.25)}}
.hrow{display:flex;align-items:baseline;gap:18px;flex-wrap:wrap}
#title{font-size:44px;font-weight:900;letter-spacing:-.5px}#desc{font-size:20px;opacity:.92}
#timer{margin-left:auto;font-size:20px;font-variant-numeric:tabular-nums;opacity:.95}
.steps{display:flex;gap:8px;margin-top:16px}
.step{flex:1;background:#ffffff22;border-radius:10px;padding:8px 12px;font-size:15px;opacity:.6;position:relative}
.step b{display:block;font-size:17px}.step.done{opacity:.85}.step.cur{opacity:1;background:#ffffff44;outline:2px solid #fff}
.bar{height:10px;background:#ffffff33;border-radius:99px;margin-top:12px;overflow:hidden}
#fill{height:100%;width:0;background:#fff;border-radius:99px;transition:width .4s linear}
#barlabel{font-size:15px;margin-top:6px;opacity:.95;min-height:22px}
/* 카메라 */
#cam{width:100%;aspect-ratio:4/3;max-height:430px;background:#111;border-radius:10px;display:flex;align-items:center;
 justify-content:center;color:#999;overflow:hidden}#cam img{width:100%;height:100%;object-fit:contain}
/* 센서 */
.groups{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.grp{background:var(--soft);border-radius:10px;padding:10px 12px}.grp h3{font-size:13px;margin:0 0 6px;color:var(--mut)}
.kv{display:flex;justify-content:space-between;padding:3px 0;font-size:15px}.kv span:first-child{color:var(--mut)}
.kv .v{font-weight:700;color:#57606a}.v.bad{color:var(--emer)}.v.warn{color:var(--warn)}.v.good{color:var(--ok)}.v.info{color:var(--info)}
/* 알림·타임라인 */
ul{list-style:none;margin:0;padding:0;max-height:200px;overflow:auto}
.al{display:flex;gap:10px;align-items:center;padding:7px 0;border-bottom:1px solid var(--soft);font-size:15px}
.tag{font-size:12px;padding:2px 8px;border-radius:99px;color:#fff;font-weight:700;white-space:nowrap}
.t{color:var(--mut);font-variant-numeric:tabular-nums;font-size:13px;white-space:nowrap}
#tl{max-height:250px;overflow:auto;padding-left:4px}
.ev{position:relative;padding:0 0 12px 18px;border-left:2px solid var(--line);margin-left:6px}
.ev::before{content:"";position:absolute;left:-7px;top:4px;width:12px;height:12px;border-radius:50%;background:var(--mut)}
.ev.emergency::before{background:var(--emer)}.ev.warning::before{background:var(--warn)}.ev.info::before{background:var(--info)}
.ev .h{font-weight:700;font-size:15px}.ev .d{font-size:14px;color:var(--mut)}
.fb{font-size:11px;background:var(--soft);border:1px solid var(--line);border-radius:6px;padding:0 6px;margin-left:6px;color:var(--mut);font-weight:500}
/* 명령 대화 */
#chat{display:flex;flex-direction:column;gap:6px;max-height:200px;min-height:40px;overflow:auto;margin-bottom:10px}
.msg{max-width:85%;padding:7px 12px;border-radius:14px;font-size:15px}.msg .w{font-size:11px;color:var(--mut)}
.msg.q{align-self:flex-end;background:#ddebfb}.msg.a{align-self:flex-start;background:var(--soft)}.msg.wait{color:var(--mut);font-style:italic}
.empty{color:var(--mut);font-size:14px}
.quick{display:flex;gap:6px;flex-wrap:wrap}button{border:0;border-radius:9px;padding:8px 13px;font:inherit;font-weight:700;cursor:pointer}
.quick button{background:var(--soft);border:1px solid var(--line);color:var(--fg);font-weight:600}
.quick button.main{background:var(--emer);color:#fff;border:0}
form{display:flex;gap:8px;margin-top:8px}input{flex:1;background:var(--soft);border:1px solid var(--line);border-radius:9px;padding:9px 12px;font:inherit}
form button{background:#1f2328;color:#fff}.col{display:flex;flex-direction:column;gap:16px}
@media(max-width:1000px){main{grid-template-columns:1fr}.groups{grid-template-columns:1fr}}
</style></head><body>
<header><h1>1인 가구 어르신 낙상 돌봄</h1><span class="pill" id="p-cam">카메라</span><span class="pill" id="p-imu">허리 센서</span>
 <span class="pill ok">현관 Arduino</span><span class="clock" id="clock"></span><button id="stop">시연 중지</button></header>
<main>
 <section id="hero"><div class="hrow"><div id="title">-</div><div id="desc"></div><div id="timer"></div></div>
  <div class="steps"><div class="step" id="s0"><b>평소</b>이상 없음</div><div class="step" id="s1"><b>쓰러짐 감지</b>카메라·허리 충격</div>
   <div class="step" id="s2"><b>확인 중</b><span id="s2d">확인 부저</span></div><div class="step" id="s3"></div></div>
  <div class="bar"><div id="fill"></div></div><div id="barlabel"></div></section>
 <div class="col">
  <div class="card"><h2>카메라 · 자세 인식 (Jetson pose)</h2><div id="cam">카메라 없이 실행 중</div></div>
  <div class="card"><h2>명령 · 대화</h2><div id="chat"><div class="empty">버튼을 누르거나 말을 보내면 여기에 답이 나옵니다.</div></div>
   <div class="quick"><button class="main" data-q="경보 꺼줘">경보 꺼줘</button><button data-q="지금 어때?">지금 어때?</button>
    <button data-q="부저만 꺼">부저만 꺼</button><button data-q="불 꺼">불 꺼</button></div>
   <form id="f"><input id="q" placeholder="예: 괜찮대 경보 멈춰" autocomplete="off"><button>보내기</button></form></div>
 </div>
 <div class="col">
  <div class="card"><h2>센서</h2><div class="groups">
   <div class="grp"><h3>카메라</h3><div id="g-cam"></div></div>
   <div class="grp"><h3>허리 센서 (Nano IMU)</h3><div id="g-imu"></div></div>
   <div class="grp"><h3>현관 (Arduino)</h3><div id="g-home"></div></div></div></div>
  <div class="card"><h2>보호자 알림 (MQTT)</h2><ul id="alerts"><li class="empty">아직 보낸 알림 없음</li></ul></div>
  <div class="card"><h2>사건 기록</h2><div id="tl"><div class="empty">아직 없음</div></div></div>
 </div>
</main>
<script>
const $=id=>document.getElementById(id);
const BG={none:"var(--normal)",info:"var(--info)",warning:"var(--warn)",emergency:"var(--emer)"};
const LV={none:"평소",info:"알림",warning:"주의",emergency:"위급"};
const DESC={normal:"이상 없음",night_walk:"밤에 걷는 중 · 무드등을 켰습니다",dark_noise:"어두운 곳에서 큰 소리 · 불을 켰습니다",
 fall_wait:"쓰러짐 감지 · 잠시 지켜보는 중",fall_check:"괜찮은지 확인 중 · 허리 센서를 흔들면 응답",
 fall_acked:"괜찮다고 응답함 · 계속 지켜보는 중",fall_unresponsive:"응답 없음 · 사이렌 · 보호자에게 위급 알림",fall_recovered:"다시 일어났습니다"};
let SHORT=3,LONG=10;
const PO={none:"-",standing:"서 있음",sitting:"앉음",lying:"누움"},LED={off:"꺼짐",on:"켜짐",blink_slow:"천천히 깜빡",blink_fast:"빠르게 깜빡"},
 BZ={off:"꺼짐",short:"확인음",siren:"사이렌"};
const kv=(k,v,c)=>`<div class="kv"><span>${k}</span><span class="v ${c||""}">${v}</span></div>`;
const esc=t=>t.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
let camShown=false,chatKey="",tlKey="";
function hero(s){
 const sc=s.scene||{},r=s.rule||"normal",fallen=sc.fall_state==="fallen",ly=sc.lying_s||0;
 let bg=BG[s.level]||BG.none;if(r==="fall_acked")bg="var(--info)";if(r==="fall_recovered")bg="var(--ok)";
 $("hero").style.background=bg;$("hero").className=s.level==="emergency"?"emergency":"";
 $("title").textContent=s.rule_ko;$("desc").textContent=DESC[r]||"";
 $("timer").textContent=fallen?`쓰러진 지 ${ly.toFixed(1)}초`:"";
 const cur=!fallen?0:(r==="fall_unresponsive"||r==="fall_acked")?3:r==="fall_check"?2:1;
 for(let i=0;i<4;i++){$("s"+i).className="step"+(i<cur?" done":i===cur?" cur":"")}
 SHORT=s.short_s||SHORT;LONG=s.long_s||LONG;$("s2d").textContent=`${SHORT}초 · 확인 부저`;
 $("s3").innerHTML=r==="fall_acked"?"<b>괜찮다고 응답 ✓</b>흔들기로 응답, 사이렌 안 울림":`<b>응답 없음</b>${LONG}초 · 사이렌·보호자`;
 let p=0,lab="";
 if(fallen&&r!=="fall_acked"&&r!=="fall_unresponsive"){
  if(ly<SHORT){p=ly/SHORT;lab=`확인 부저까지 ${(SHORT-ly).toFixed(1)}초`}
  else{p=(ly-SHORT)/(LONG-SHORT);lab=`사이렌까지 ${Math.max(0,LONG-ly).toFixed(1)}초 · 허리를 흔들면 멈춤`}}
 else if(r==="fall_unresponsive"){p=1;lab="보호자 폰에 위급 알림을 보냈습니다 · '경보 꺼줘'로 해제"}
 else if(r==="fall_acked"){p=1;lab="응답 뒤에도 60초 넘게 누워 있으면 다시 확인합니다"}
 $("fill").style.width=Math.min(100,p*100)+"%";$("barlabel").textContent=lab;
}
function sensors(s){
 const sc=s.scene;if(!sc)return;
 $("g-cam").innerHTML=kv("사람",sc.people+"명")+kv("자세",PO[sc.posture],sc.posture==="lying"?"bad":"")+
  kv("낙상",{none:"없음",fallen:"쓰러짐",recovered:"일어남"}[sc.fall_state],sc.fall_state==="fallen"?"bad":sc.fall_state==="recovered"?"good":"");
 $("g-imu").innerHTML=kv("연결",sc.wearable_ok?"연결됨":"끊김",sc.wearable_ok?"":"bad")+kv("충격",sc.impact?"감지":"없음",sc.impact?"bad":"")+
  kv("누움",sc.imu_lying?"누움":"아님",sc.imu_lying?"warn":"")+kv("흔들기 응답",sc.ack?"괜찮음":"-",sc.ack?"info":"");
 $("g-home").innerHTML=kv("조도",`${sc.light} · ${sc.is_dark?"어두움":"밝음"}`)+kv("소리",sc.loud?"큼":"조용",sc.loud?"warn":"")+
  kv("LED",LED[s.led]||s.led,s.led==="blink_fast"?"bad":"")+kv("부저",BZ[s.buzz]||s.buzz,s.buzz==="siren"?"bad":s.buzz==="short"?"warn":"");
 $("p-imu").className="pill "+(sc.wearable_ok?"ok":"bad");$("p-cam").className="pill "+(s.camera?"ok":"bad");
}
function alerts(s){if(s.alerts.length)$("alerts").innerHTML=s.alerts.map(a=>
 `<li class="al"><span class="t">${a.t}</span><span class="tag" style="background:${BG[a.level]}">${LV[a.level]}</span>${a.text}</li>`).join("")}
function timeline(s){
 const key=s.logs.length+"|"+(s.logs[s.logs.length-1]||"");if(key===tlKey)return;tlKey=key;
 const g=[];for(const l of s.logs){const [t,...r]=l.split(" ");const m=r.join(" ");
  if(!g.length||g[g.length-1].t!==t)g.push({t,items:[],fb:false,lv:"none",title:""});const e=g[g.length-1];
  if(m.startsWith("LLM 응답 없음")){e.fb=true;continue}
  const a=m.match(/^보호자 알림: (.*)/);if(a&&!e.title){e.title=a[1];const al=s.alerts.find(x=>x.t===t);if(al)e.lv=al.level;continue}
  e.items.push(m)}
 const h=g.slice(-12).reverse().map(e=>`<div class="ev ${e.lv}"><div class="h"><span class="t">${e.t}</span> ${esc(e.title||e.items.shift()||"")}${e.fb?'<span class="fb">LLM 없이 정책대로</span>':""}</div>`+
  (e.items.length?`<div class="d">${e.items.map(esc).join(" · ")}</div>`:"")+"</div>");
 if(h.length)$("tl").innerHTML=h.join("");
}
function chat(ch){
 const last=ch[ch.length-1],wait=!!last&&last.who!=="답",key=ch.length+(wait?"w":"");if(key===chatKey||!ch.length)return;chatKey=key;
 const h=ch.map(m=>`<div class="msg ${m.who==="답"?"a":"q"}"><div class="w">${m.t} ${m.who}</div>${esc(m.text)}</div>`);
 if(wait)h.push('<div class="msg a wait">처리 중…</div>');$("chat").innerHTML=h.join("");$("chat").scrollTop=1e6;
}
async function tick(){
 $("clock").textContent=new Date().toLocaleTimeString("ko-KR");
 let s;try{s=await (await fetch("/state")).json()}catch(e){if(stopped)$("title").textContent="시연 중지";$("desc").textContent=stopped?"시연을 멈췄습니다 (LED·부저 끔). 다시 하려면 Jetson에서 다시 실행":"에이전트 연결 끊김";return}
 if(s.camera&&!camShown){$("cam").innerHTML='<img src="/video">';camShown=true}
 hero(s);sensors(s);alerts(s);timeline(s);chat(s.chat||[]);
}
async function send(q){if(!q)return;await fetch("/command",{method:"POST",body:q});tick()}
$("f").onsubmit=e=>{e.preventDefault();send($("q").value.trim());$("q").value=""};
document.querySelectorAll("[data-q]").forEach(b=>b.onclick=()=>send(b.dataset.q));
let stopped=false;
// 확인 창(confirm)은 브라우저·앱 안 창에서 막힐 수 있어 두 번 누르기로 확인
let armed=0;
$("stop").onclick=async()=>{const b=$("stop");
 if(Date.now()-armed>3000){armed=Date.now();b.textContent="한 번 더 누르면 중지";b.style.color="var(--emer)";
  setTimeout(()=>{if(!stopped){b.textContent="시연 중지";b.style.color=""}},3000);return}
 stopped=true;b.disabled=true;b.textContent="중지함";await fetch("/stop",{method:"POST"}).catch(()=>{});$("title").textContent="시연 중지"};
setInterval(tick,500);tick();
</script></body></html>"""
