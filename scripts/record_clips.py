"""조각 6 검증 영상 녹화: 카메라 미리보기 + 동작 영상 녹화 웹 화면 (Jetson에서 실행, 표준 라이브러리 http.server).

  /usr/bin/python3 scripts/record_clips.py                  # http://<jetson>:5001
  ssh -N -L 5001:localhost:5001 hansungai@<jetson>         # 학교망이 포트를 막으면 노트북에서 터널 → http://localhost:5001

- 동작 버튼(키 1~4): 그 동작 영상 하나를 clips/<동작>_<번호>.mp4로 녹화, 스페이스 = 정지·저장
- 긴 녹화: clips/takes/take_<번호>.mp4 하나로 계속 찍고, 녹화 중 동작 키 = 구간 시작, Enter = 구간 끝,
  스페이스 = 정지 후 구간마다 clips/<동작>_<번호>.mp4로 자동 자름(1.5초 미만 구간은 버림)
- 자동 녹화: 순서(예: sit,stand,fall,lie)와 구간 초를 정하면 아무것도 안 눌러도 구간이 바뀜
- 저장 파일의 FPS는 녹화 중 실제로 받은 프레임 수 / 시간으로 다시 써서 재생 시간이 실제 시간과 같다
  (USB 웹캠은 밝기에 따라 20~30 fps로 바뀌어서, 고정 FPS로 쓰면 넘어지는 속도가 틀어짐)
- 화면의 시계·REC 글자는 미리보기에만 그리고 저장 영상에는 넣지 않는다. 기록은 clips/log.csv
- 표시 없이 찍은 긴 녹화는 scripts/cut_clips.py로 직접 자른다
"""
import argparse, cv2, glob, json, os, threading, time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

_ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_ap.add_argument("--out", default="clips", help="저장 폴더 (기본 clips/)")
_ap.add_argument("--port", type=int, default=5001)
_args = _ap.parse_args()
CLIPS = os.path.abspath(_args.out)
os.makedirs(CLIPS, exist_ok=True)
ACTIONS = ['fall', 'lie', 'sit', 'stand']
W, H, FPS = 640, 480, 15

def opencam():
    for d in sorted(glob.glob('/dev/video*')):
        c = cv2.VideoCapture(d, cv2.CAP_V4L2)
        c.set(cv2.CAP_PROP_FRAME_WIDTH, W); c.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        if c.isOpened() and c.read()[0]:
            return c
        c.release()
    return None

lock = threading.Lock()
st = {'cap': opencam(), 'jpg': None, 'writer': None, 'rec_name': None, 'rec_t0': 0, 'rec_n': 0, 'fails': 0, 'msg': '', 'ts': deque(maxlen=60), 'take': False, 'marks': [], 'seg': None, 'auto': None}

def next_name(action):
    n = 1
    while os.path.exists(os.path.join(CLIPS, f'{action}_{n:02d}.mp4')):
        n += 1
    return f'{action}_{n:02d}'

def grab():
    while True:
        cap = st['cap']
        ok, f = cap.read() if cap is not None else (False, None)
        if not ok:
            st['fails'] += 1
            if st['fails'] > 10:
                if cap is not None: cap.release()
                time.sleep(0.5); st['cap'] = opencam(); st['fails'] = 0
            else:
                time.sleep(0.05)
            continue
        st['fails'] = 0
        st['ts'].append(time.time())
        with lock:
            if st['writer'] is not None:
                st['writer'].write(f); st['rec_n'] += 1
            rec = st['rec_name']; seg = st['seg']
        v = f.copy()
        cv2.putText(v, time.strftime('%H:%M:%S'), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if rec:
            cv2.circle(v, (W - 30, 25), 10, (0, 0, 255), -1)
            cv2.putText(v, f'REC {rec} {time.time() - st["rec_t0"]:.1f}s', (W - 330, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            au = st['auto']
            if au:
                el = time.time() - au['t0']; i = min(int(el // au['sec']), len(au['seq']) - 1)
                left = au['sec'] - (el - i * au['sec'])
                nxt = au['seq'][i + 1] if i + 1 < len(au['seq']) else 'END'
                cv2.putText(v, f'{au["seq"][i].upper()}  {left:4.1f}s  -> {nxt}', (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3)
            if st['take']:
                label = f'[{seg[0]}]' if seg else '(no action)'
                cv2.putText(v, f'{label}  marked {len(st["marks"])}', (10, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255) if seg else (200, 200, 200), 2)
        _, j = cv2.imencode('.jpg', v, [cv2.IMWRITE_JPEG_QUALITY, 70])
        st['jpg'] = j.tobytes()

def mark(action):
    # 긴 녹화 중: 이전 구간을 닫고 새 구간 시작
    with lock:
        n = st['rec_n']
        if st['seg']:
            st['marks'].append((st['seg'][0], st['seg'][1], n))
        st['seg'] = (action, n)
        return f'구간 시작: {action} ({n / max(st["rec_fps"], 1):.1f}초 지점)'

def mark_end():
    with lock:
        if not st['take']:
            return '긴 녹화 중 아님'
        if not st['seg']:
            return '열린 구간 없음'
        a, s0 = st['seg']; st['marks'].append((a, s0, st['rec_n'])); st['seg'] = None
        return f'구간 끝: {a} ({(st["rec_n"] - s0) / max(st["rec_fps"], 1):.1f}초 길이), 지금까지 {len(st["marks"])}개'

def auto_run(seq, sec):
    r = take_start()
    if not r.startswith('긴 녹화 녹화 시작'):
        st['msg'] = r; return
    t0 = time.time()
    st['auto'] = {'seq': seq, 'sec': sec, 't0': t0}
    for i, a in enumerate(seq):
        while time.time() < t0 + i * sec:
            if not st['take']: st['auto'] = None; return
            time.sleep(0.02)
        st['msg'] = mark(a)
    while time.time() < t0 + len(seq) * sec:
        if not st['take']: st['auto'] = None; return
        time.sleep(0.02)
    st['auto'] = None
    st['msg'] = stop()

def take_start():
    with lock:
        if st['writer'] is not None:
            return f'이미 녹화 중: {st["rec_name"]}'
    os.makedirs(os.path.join(CLIPS, 'takes'), exist_ok=True)
    n = 1
    while os.path.exists(os.path.join(CLIPS, 'takes', f'take_{n:02d}.mp4')): n += 1
    r = start(None, os.path.join('takes', f'take_{n:02d}'))
    with lock:
        st['take'], st['marks'], st['seg'] = True, [], None
    return '긴 녹화 ' + r

def start(action, name=None):
    with lock:
        if st['writer'] is not None:
            return f'이미 녹화 중: {st["rec_name"]}'
        name = name or next_name(action)
        ts = list(st['ts'])
        fps = round((len(ts) - 1) / (ts[-1] - ts[0])) if len(ts) > 10 and ts[-1] > ts[0] else FPS
        st['writer'] = cv2.VideoWriter(os.path.join(CLIPS, name + '.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
        st['rec_fps'] = fps
        st['rec_name'], st['rec_t0'], st['rec_n'] = name, time.time(), 0
        return f'녹화 시작: {name}'

def refps(path, fps):
    # 녹화 중 실제 프레임 속도로 파일을 다시 써서 재생 시간이 실제 시간과 같게 한다
    tmp = path + '.tmp.mp4'
    c = cv2.VideoCapture(path)
    w = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
    while True:
        ok, f = c.read()
        if not ok: break
        w.write(f)
    c.release(); w.release()
    os.replace(tmp, path)

def split(path, fps, marks):
    made = []
    c = cv2.VideoCapture(path); frames = []
    while True:
        ok, f = c.read()
        if not ok: break
        frames.append(f)
    c.release()
    for a, s0, s1 in marks:
        if s1 - s0 < fps * 1.5:  # 1.5초 미만은 실수로 누른 것으로 보고 버림
            continue
        name = next_name(a)
        w = cv2.VideoWriter(os.path.join(CLIPS, name + '.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))
        for f in frames[s0:s1]: w.write(f)
        w.release(); made.append((name, a, s0, s1))
    return made

def stop():
    with lock:
        if st['writer'] is None:
            return '녹화 중 아님'
        st['writer'].release()
        name, n, dt = st['rec_name'], st['rec_n'], time.time() - st['rec_t0']
        st['writer'], st['rec_name'] = None, None
    fps = round(n / dt, 2) if dt > 0 and n > 1 else FPS
    refps(os.path.join(CLIPS, name + '.mp4'), fps)
    if st['take']:
        with lock:
            if st['seg']:
                st['marks'].append((st['seg'][0], st['seg'][1], n))
            marks, st['take'], st['seg'] = list(st['marks']), False, None
        made = split(os.path.join(CLIPS, name + '.mp4'), fps, marks)
        with open(os.path.join(CLIPS, 'log.csv'), 'a') as fp:
            fp.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")},{name},{n},{dt:.2f},{fps}\n')
            for c, a, s0, s1 in made:
                fp.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")},{c},{s1 - s0},{(s1 - s0) / fps:.2f},{fps},from {name} frames {s0}-{s1}\n')
        return f'긴 녹화 저장: {name}.mp4 ({dt:.1f}초) → 잘라 만든 파일 {len(made)}개: ' + ', '.join(c for c, *_ in made)
    with open(os.path.join(CLIPS, 'log.csv'), 'a') as fp:
        fp.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")},{name},{n},{dt:.2f},{fps}\n')
    return f'저장: {name}.mp4 ({dt:.1f}초, {n}프레임, {fps} fps)'

def discard_last():
    with lock:
        if st['writer'] is not None:
            return '녹화 중에는 못 지움'
    files = sorted(glob.glob(os.path.join(CLIPS, '*.mp4')), key=os.path.getmtime)
    if not files:
        return '지울 파일 없음'
    os.makedirs(os.path.join(CLIPS, 'discarded'), exist_ok=True)
    os.rename(files[-1], os.path.join(CLIPS, 'discarded', os.path.basename(files[-1]) + f'.{int(time.time())}'))
    return f'버림(discarded 폴더로 이동): {os.path.basename(files[-1])}'

def status():
    counts = {a: len(glob.glob(os.path.join(CLIPS, f'{a}_*.mp4'))) for a in ACTIONS}
    au = st['auto']
    if au:
        el = time.time() - au['t0']; i = min(int(el // au['sec']), len(au['seq']) - 1)
        autos = f"{au['seq'][i]} {au['sec'] - (el - i * au['sec']):.0f}초 남음 ({i + 1}/{len(au['seq'])})"
    else:
        autos = None
    return {'auto': autos, 'take': st['take'], 'seg': st['seg'][0] if st['seg'] else None, 'nmarks': len(st['marks']), 'rec': st['rec_name'], 'sec': round(time.time() - st['rec_t0'], 1) if st['rec_name'] else 0,
            'counts': counts, 'msg': st['msg'], 'cam': st['cap'] is not None}

PAGE = '''<!doctype html><html><head><meta charset="utf-8"><title>녹화</title><style>
body{margin:0;background:#111;color:#eee;font:16px -apple-system,sans-serif;display:flex;height:100vh}
#v{flex:1;display:flex;align-items:center;justify-content:center}#v img{max-width:100%;max-height:100vh}
#p{width:300px;padding:16px;background:#1c1c1c;overflow:auto}
button{display:block;width:100%;margin:6px 0;padding:12px;font-size:16px;border:0;border-radius:6px;cursor:pointer}
.a{background:#2d6cdf;color:#fff}.s{background:#d33;color:#fff;font-size:20px;padding:18px}.d{background:#444;color:#ddd}.t{background:#e08a00;color:#fff;font-size:18px}.e{background:#666;color:#fff}
#msg{margin:12px 0;min-height:3em;color:#9f9}table{width:100%;margin-top:8px}td{padding:2px 4px}
</style></head><body><div id="v"><img src="/stream"></div><div id="p">
<div style="background:#2a2a2a;padding:8px;border-radius:6px;margin-bottom:10px">
<div>자동 녹화 (아무것도 안 눌러도 됨)</div>
<input id="seq" value="sit,stand,fall,lie" style="width:95%;margin:6px 0;padding:6px;font-size:15px">
<div>구간 <input id="sec" value="30" style="width:50px;padding:4px;font-size:15px"> 초</div>
<button class="t" onclick="go('/auto?seq='+document.getElementById('seq').value+'&sec='+document.getElementById('sec').value)">▶ 자동 녹화 시작</button>
<div style="font-size:12px;color:#aaa">중간에 멈추려면 스페이스(그때까지 찍힌 구간은 저장)</div></div>
<button class="t" onclick="go('/take')">● 긴 녹화 시작 (직접 표시)</button>
<div style="font-size:13px;color:#aaa;margin:4px 0 10px">긴 녹화 중: 동작 버튼(키 1~4) = 그 동작 구간 시작, Enter = 구간 끝, 스페이스 = 전체 정지·자동 자르기</div>
<div>동작 (1 넘어짐 · 2 눕기 · 3 앉기 · 4 서기)</div>
<button class="a" onclick="go('/start?a=fall')">넘어짐 fall</button>
<button class="a" onclick="go('/start?a=lie')">천천히 눕기 lie</button>
<button class="a" onclick="go('/start?a=sit')">앉기 sit</button>
<button class="a" onclick="go('/start?a=stand')">서기·걷기 stand</button>
<button class="e" onclick="go('/mark_end')">구간 끝 (Enter)</button>
<button class="s" onclick="go('/stop')">■ 정지·저장</button>
<div id="msg"></div><div id="rec"></div>
<table id="c"></table>
<button class="d" onclick="if(confirm('방금 저장한 파일을 버릴까요? (discarded 폴더로 이동)'))go('/discard')">마지막 파일 버리기</button>
</div><script>
function go(u){fetch(u).then(r=>r.text()).then(t=>{document.getElementById('msg').textContent=t;tick()})}
function tick(){fetch('/status').then(r=>r.json()).then(s=>{
document.getElementById('rec').textContent=s.auto?('▶ 자동: '+s.auto):s.rec?('● 녹화 중 '+s.rec+' '+s.sec+'초'+(s.take?(' | 구간: '+(s.seg||'없음')+' | 표시 '+s.nmarks+'개'):'')):(s.cam?'대기':'카메라 끊김, 재연결 중');
document.getElementById('c').innerHTML=Object.entries(s.counts).map(([k,v])=>'<tr><td>'+k+'</td><td>'+v+' / 10</td></tr>').join('')})}
const K={Digit1:'fall',Digit2:'lie',Digit3:'sit',Digit4:'stand'};
document.addEventListener('keydown',e=>{if(e.code==='Space'){e.preventDefault();go('/stop')}else if(e.code==='Enter'){e.preventDefault();go('/mark_end')}else if(K[e.code]){go('/start?a='+K[e.code])}});
setInterval(tick,500);tick();
</script></body></html>'''

class Hd(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def txt(self, body, ctype='text/plain; charset=utf-8'):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(200); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == '/stream':
            self.send_response(200); self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=f'); self.end_headers()
            try:
                while True:
                    j = st['jpg']
                    if j: self.wfile.write(b'--f\r\nContent-Type: image/jpeg\r\n\r\n' + j + b'\r\n')
                    time.sleep(1 / 15)
            except Exception:
                return
        if u.path == '/start':
            a = q.get('a', [''])[0]
            st['msg'] = (mark(a) if st['take'] else start(a)) if a in ACTIONS else '동작 이름 오류'
            return self.txt(st['msg'])
        if u.path == '/auto':
            with lock:
                busy = st['writer'] is not None
            if busy:
                st['msg'] = f'이미 녹화 중: {st["rec_name"]}'; return self.txt(st['msg'])
            seq = [a for a in q.get('seq', ['sit,stand,fall,lie'])[0].split(',') if a in ACTIONS]
            sec = float(q.get('sec', ['30'])[0])
            threading.Thread(target=auto_run, args=(seq, sec), daemon=True).start()
            st['msg'] = f'자동 녹화 시작: {" → ".join(seq)}, 구간 {sec:.0f}초'
            return self.txt(st['msg'])
        if u.path == '/take':
            st['msg'] = take_start(); return self.txt(st['msg'])
        if u.path == '/mark_end':
            st['msg'] = mark_end(); return self.txt(st['msg'])
        if u.path == '/stop':
            st['msg'] = stop(); return self.txt(st['msg'])
        if u.path == '/discard':
            st['msg'] = discard_last(); return self.txt(st['msg'])
        if u.path == '/status':
            return self.txt(json.dumps(status()), 'application/json')
        return self.txt(PAGE, 'text/html; charset=utf-8')

threading.Thread(target=grab, daemon=True).start()
print(f'녹화 화면: http://0.0.0.0:{_args.port}  저장: {CLIPS}', flush=True)
ThreadingHTTPServer(('0.0.0.0', _args.port), Hd).serve_forever()
