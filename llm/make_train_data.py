# 학습 데이터 생성기: 경보 장치 LLM(FunctionGemma) 파인튜닝용 dataset/llm/train.jsonl 을 만든다.
# 정답 호출은 tools/alarm_policy.json 에서 그대로 가져오므로, 정책을 고치면 다시 돌려야 한다.
#
# 핵심 아이디어 두 가지
#   1) 행 하나 = 대화를 한 단계까지만 자른 것. (강의 노트북이 마지막 assistant 메시지에만 loss 를
#      걸기 때문. cut_episode 참고)
#   2) eval 과 같거나 비슷한 문장·장면은 버린다. (외운 문장으로 점수가 부풀지 않게. build_rows 참고)
# 같은 seed + 같은 eval 파일이면 항상 같은 바이트가 나온다. (난수는 random.Random(seed) 하나만 씀)
#
# 실행 (저장소 맨 위 폴더에서)
#   python -m llm.make_train_data                          # 기본 --n 1500 --seed 845
#   python -m llm.make_train_data --n 200 --out /tmp/t.jsonl
# 만든 뒤에는 python -m llm.check_dataset 으로 검사한다.
import argparse
import json
import random
from collections import Counter
from collections.abc import Iterable
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from llm.prompts import SYSTEM_PROMPT
from tools.check_policy import _lying_level, load_all, match_rule

Json = dict[str, Any]

# 이벤트 행의 user 문장. 항상 똑같아서, eval 과 겹침을 볼 때는 문장 대신 get_scene 결과(장면)를 비교한다.
EVENT_USER = "[이벤트] 이상 감지"
# eval 문장과의 유사도(SequenceMatcher ratio)가 이 값 이상이면 "비슷하다"고 보고 학습 행을 버린다.
# 예: eval "음악 틀어" vs 학습 "음악 틀어줘" -> 0.8 이상이라 버림 (llm.check_dataset 도 같은 값을 씀)
SIMILARITY_THRESHOLD = 0.8
# get_scene 호출 하나. 이벤트·상태 질문은 항상 이것부터 시작한다 (check_dataset 도 이 모양과 비교).
GET_SCENE: Json = {"name": "get_scene", "arguments": {}}

# 행 종류. event=이상 감지 이벤트, command=경보 해제 같은 명령, status="지금 어때?", no_tool=도구 없이 말로만 답.
# build_rows 가 이 순서대로 종류별 개수를 채운다.
KINDS = ["event", "command", "status", "no_tool"]
# 종류별 비율. no_tool 은 적지 않고 나머지(1 - 0.55 - 0.20 - 0.08 = 0.17)로 계산한다. (n=1500 -> 825/300/120/255)
KIND_RATIOS = {"event": 0.55, "command": 0.20, "status": 0.08}

# 명령 종류별로 뽑힐 가중치 (경보 해제를 가장 자주). 키는 정책 commands 의 id 와 같아야 한다.
COMMAND_WEIGHTS = {"alarm_off": 4, "buzzer_off": 3, "led_off": 3}
# 명령 문장을 만들 때, 조각을 조합하지 않고 정책 commands[].examples 의 예시 문장을 그대로 쓸 확률.
EXAMPLE_PROBABILITY = 0.15

# [명령 문장 조각] 문장 = 앞말 + 대상 + ("좀 ") + 끝말. 존댓말·반말·짧은 말이 섞이도록 조각을 여러 개 둔다.
# 예: "시끄러워 부저 좀 꺼 줘" = BUZZER_PREFIXES + BUZZER_TARGETS + MIDDLES + OFF_ENDINGS
# 끝말은 끄기 계열(OFF_ENDINGS)과 멈추기 계열(STOP_ENDINGS), 그리고 대상별 전용 끝말이 있다.
OFF_ENDINGS = [
    "꺼",
    "꺼줘",
    "꺼 줘",
    "꺼 주세요",
    "꺼 줄래?",
    "꺼 주실래요?",
    "꺼라",
    "꺼봐",
    "끄자",
    "끄고 싶어",
]
STOP_ENDINGS = [
    "멈춰",
    "멈춰줘",
    "멈춰 줘",
    "멈춰 주세요",
    "그만해",
    "중지해줘",
    "해제해줘",
    "해제해 주세요",
]
MIDDLES = ["", "", "좀 "]
# 보호자가 "괜찮다더라" 하고 전하는 말 -> alarm_off. ("괜찮으셔?" 처럼 묻는 말은 상태 질문)
GUARDIAN_ALARM_TEXTS = [
    "괜찮대",
    "엄마 괜찮대",
    "아빠 괜찮으시대",
    "통화해 보니 괜찮대",
    "할머니 괜찮다고 하셔",
    "어머니랑 연락됐어, 괜찮으시대",
    "아버지가 그냥 앉으신 거래",
    "내가 확인했어, 괜찮으셔",
]
# alarm_off 문장을 위 전언에서 뽑을 확률
GUARDIAN_PROBABILITY = 0.2

# 대상별 조각. alarm_off(경보 전부) / buzzer_off(소리만) / led_off(불만) 로 갈리는 말을 일부러 섞는다.
# "부저만", "LED만" 처럼 한쪽만 끄라는 말이 "전부" 와 구별되어야 한다.
ALARM_TARGETS = ["경보", "알람", "비상 경보", "모든 경보", "경보 전부", "전부", "다", "싹 다"]
ALARM_PREFIXES = [
    "",
    "",
    "",
    "이제 괜찮아 ",
    "괜찮아 ",
    "응급 상황 아니야 ",
    "오탐이야 ",
    "별일 아니야 ",
]
BUZZER_TARGETS = [
    "부저",
    "부저만",
    "사이렌",
    "사이렌만",
    "경보음",
    "소리",
    "소리만",
    "삑삑 소리",
    "부저 소리",
]
BUZZER_PREFIXES = ["", "", "", "시끄러워 ", "너무 시끄러워 "]
BUZZER_ENDINGS = ["그만 울려", "그만 울려 줘"]
LED_TARGETS = ["불", "불만", "LED", "LED만", "엘이디", "led", "조명", "전등", "LED 불"]
LED_PREFIXES = ["", "", "", "눈부셔 ", "불빛 때문에 눈부셔 "]
LED_ENDINGS = ["그만 깜빡여"]

# 명령을 수행한 뒤 마지막 보고 문장. 실제로 부른 도구만 말한다. (프롬프트: 부르지 않은 것을 했다고 하지 않음)
# 예: buzzer_off 는 "LED는 건드리지 않았습니다" 처럼 안 한 것은 안 했다고 적는다.
COMMAND_REPLIES = {
    "alarm_off": [
        "경보를 해제했습니다. 해제 알림을 보내고 LED와 부저를 껐습니다.",
        "알림으로 경보 해제를 알리고 LED와 부저를 모두 껐습니다.",
        "경보를 모두 껐습니다. 해제 알림을 보냈고 LED와 부저도 꺼진 상태입니다.",
    ],
    "buzzer_off": [
        "부저를 껐습니다.",
        "부저 소리를 멈췄습니다.",
        "부저를 껐습니다. LED는 건드리지 않았습니다.",
    ],
    "led_off": [
        "LED를 껐습니다.",
        "불을 껐습니다.",
        "LED를 껐습니다. 부저는 건드리지 않았습니다.",
    ],
}

# "지금 어때?" 류 상태 질문. 이 문장이 오면 get_scene 을 불러야 한다.
STATUS_TEXTS = [
    "지금 어때?",
    "엄마 지금 어때?",
    "아빠 괜찮으셔?",
    "어머니 지금 뭐 하셔?",
    "아버지 별일 없으셔?",
    "할머니 잘 계셔?",
    "엄마 괜찮으셔?",
    "아빠 괜찮아?",
    "어머니 괜찮으신 거야?",
    "할머니 괜찮으신지 봐 줘",
    "아버지 괜찮은지 확인해 줘",
    "엄마 괜찮으신가?",
    "지금 상황 어때?",
    "상황 알려줘",
    "현재 상태 알려 줘",
    "지금 방 어때?",
    "이상 없어?",
    "지금 뭐 보여?",
    "상황 좀 알려줄래?",
    "현재 상황 보고해 줘",
    "지금 어떤 상태야?",
    "장면 확인해 줘",
    "지금 사람 있어?",
    "지금 밝아?",
    "누워 있는 사람 있어?",
    "소리 나는 거 있어?",
    "주변 상황 알려 주세요",
    "상태 보고",
    "지금 괜찮아?",
    "방 안 한번 봐 줘",
    "현재 장면이 어떻지?",
]

# [도구 없이 답하는 문장들] 인사·잡담·장치 질문은 말로만 답한다.
# 장치에 없는 기능(에어컨, 음악, 문 …)은 도구를 지어내지 말고 "못 한다"고 답해야 한다 -> UNSUPPORTED_*.
# APPLIANCES x APPLIANCE_VERBS 는 "에어컨 꺼줘" 처럼 조합한다. ("꺼줘" 는 경보 끄기 명령과 끝말이 같아서,
# 대상을 보고 구별하게 하려는 것)
GREETINGS_HELLO = ["안녕", "안녕하세요", "안녕!", "하이", "반가워", "처음 뵙겠습니다", "잘 있었어?"]
GREETINGS_THANKS = [
    "고마워",
    "고마워요",
    "감사합니다",
    "수고했어",
    "잘했어",
    "수고하셨어요",
    "땡큐",
]
GREETINGS_OTHER = ["좋아", "ㅎㅎ", "응", "알겠어", "그래", "심심해", "오늘 좀 피곤하다", "음..."]
CAPABILITY_TEXTS = [
    "넌 뭘 할 수 있어?",
    "뭐 할 수 있어?",
    "도움말",
    "사용법 알려줘",
    "어떤 기능이 있어?",
    "너 뭐 하는 장치야?",
    "너 누구야?",
    "넌 무슨 장치를 제어해?",
    "어떻게 쓰는 거야?",
]
APPLIANCES = ["에어컨", "선풍기", "TV", "히터", "가습기", "공기청정기", "보일러", "라디오"]
APPLIANCE_VERBS = ["켜줘", "꺼줘", "켜 주세요", "꺼 줄래?", "좀 켜 봐", "좀 꺼 줘", "켜", "꺼"]
UNSUPPORTED_TEXTS = [
    "문 열어줘",
    "문 잠가 줘",
    "커튼 쳐 줘",
    "카메라로 사진 찍어 줘",
    "영상 녹화해 줘",
    "온도 몇 도야?",
    "습도 알려줘",
    "날씨 알려줘",
    "오늘 날씨 어때?",
    "음악 틀어줘",
    "노래 불러줘",
    "전화 걸어 줘",
    "문자 보내줘",
    "이메일 보내줘",
    "LED 색깔 빨간색으로 바꿔줘",
    "LED 밝기를 50%로 해줘",
    "부저 소리 크기 키워줘",
    "2 곱하기 3은?",
    "오늘 무슨 요일이야?",
    "내일 일정 알려줘",
    "타이머 5분 맞춰줘",
    "play some music",
    "what's the temperature?",
]
HELLO_REPLIES = [
    "안녕하세요! 이상 상황을 지켜보고 있습니다. 필요한 게 있으면 말씀해 주세요.",
    "안녕하세요. 저는 어르신의 낙상을 지켜보는 돌봄 도우미입니다.",
]
THANKS_REPLIES = [
    "별말씀을요. 이상이 생기면 바로 알려 드리겠습니다.",
    "감사합니다. 계속 지켜보고 있겠습니다.",
]
OTHER_REPLIES = ["네, 필요하면 말씀해 주세요.", "알겠습니다. 이상 상황은 계속 지켜보겠습니다."]
CAPABILITY_REPLIES = [
    (
        "저는 장면을 읽어 상태를 알려 주고, 이상이 있으면 휴대폰 알림을 보내며 LED와 부저를 다룹니다. "
        "경보를 끄라고 하시면 끌 수 있습니다."
    ),
    (
        "카메라와 허리 센서로 장면을 읽고 낙상이 있으면 알림, LED, 부저로 알립니다. "
        "경보 해제와 상태 확인도 할 수 있습니다."
    ),
]
UNSUPPORTED_REPLIES = [
    "죄송하지만 그 기능은 이 장치에 없습니다. 장면 확인, 알림 전송, LED, 부저만 다룰 수 있습니다.",
    "그 기능은 지원하지 않습니다. 저는 장면 읽기, 휴대폰 알림, LED, 부저만 할 수 있습니다.",
]

# 이벤트가 끝난 뒤의 보고 문장 틀 (장면 규칙 id -> 문장 후보). {..} 자리는 event_report 가 장면 값으로 채운다.
#   {lying_s}=쓰러진(누운) 뒤 지난 시간, {where}=사람이 안 보이면 "카메라 밖에서 ", {bright}="밝은"/"어두운",
#   {people_text}=보이는 사람 설명
# 주의: 문장 내용은 규칙의 실제 호출과 맞아야 한다. (예: fall_wait 는 알림을 보내지 않았다고 적는다)
# 키가 정책 scene_rules 의 id 와 다르면 event_report 에서 KeyError 가 난다.
REPORTS = {
    "fall_unresponsive": [
        (
            "{where}쓰러진 지 {lying_s:g}초가 지나도 응답이 없어 긴급 알림을 보내고 LED를 빠르게 "
            "깜빡이며 사이렌을 울렸습니다."
        ),
        (
            "{where}쓰러지고 {lying_s:g}초 동안 흔들어 응답하지 않아 긴급 알림과 함께 LED 빠른 점멸과 "
            "사이렌을 켰습니다."
        ),
        "{where}낙상 후 {lying_s:g}초째 응답이 없어 긴급 알림, 빠른 LED 점멸, 사이렌으로 경보했습니다.",
    ],
    "fall_acked": [
        (
            "{where}쓰러졌지만 착용자가 흔들어 괜찮다고 응답해 알림을 보내고 LED는 켠 채 부저를 "
            "껐습니다."
        ),
        "{where}낙상 후 {lying_s:g}초에 응답이 확인되어 응답 알림을 보내고 LED를 켜고 부저를 껐습니다.",
        "{where}넘어지신 뒤 괜찮다는 응답이 와서 알림을 보냈고 부저는 끄고 불은 켰습니다.",
    ],
    "fall_check": [
        (
            "{where}쓰러진 지 {lying_s:g}초가 지나 괜찮은지 확인 알림을 보내고 LED를 켜고 부저를 짧게 "
            "울렸습니다."
        ),
        "{where}낙상 후 {lying_s:g}초라 확인 알림을 보내고 LED와 짧은 부저로 알렸습니다.",
        "{where}쓰러짐 후 {lying_s:g}초가 지나 확인 알림을 보내고 LED를 켰으며 부저를 한 번 울렸습니다.",
    ],
    "fall_wait": [
        (
            "{where}방금 쓰러진 것으로 보이지만 {lying_s:g}초밖에 되지 않아 아직 지켜보는 중입니다. "
            "알림은 보내지 않았습니다."
        ),
        "{where}쓰러진 지 얼마 안 돼 {lying_s:g}초째 상태를 보고 있습니다. 아직 경보를 울리지 않았습니다.",
        "{where}쓰러짐이 감지됐지만 {lying_s:g}초라 조금 더 지켜보겠습니다. 알림과 부저는 쓰지 않았습니다.",
    ],
    "fall_recovered": [
        "{where}쓰러졌던 분이 다시 일어난 것을 확인해 회복 알림을 보냈습니다.",
        "{where}쓰러졌다가 일어나신 것으로 보여 일어났다는 알림을 보냈습니다.",
        "{where}낙상 상태가 풀려 회복 알림만 보냈습니다.",
    ],
    "dark_noise": [
        "어두운 곳에서 큰 소리가 나 알림을 보내고 LED를 켰습니다.",
        "조도가 낮은 상태에서 큰 소리가 감지되어 알림을 보내고 불을 켰습니다.",
        "깜깜한 곳에서 큰 소리가 나서 알림을 보내고 LED를 켰습니다.",
    ],
    "night_walk": [
        "어두운데 서서 움직이셔서 넘어지지 않도록 LED를 켰습니다. 알림은 보내지 않았습니다.",
        "밤에 일어나 계신 것이 보여 무드등을 켰습니다.",
        "주변이 어두워 발밑이 보이도록 불을 켰습니다. 알림과 부저는 쓰지 않았습니다.",
    ],
    "normal": [
        "특별한 이상은 없습니다. {people_text} {bright} 곳이라 경보 없이 계속 지켜보겠습니다.",
        "경보가 필요한 상황은 아닙니다. 알림, LED, 부저는 건드리지 않았습니다.",
        "이상 징후가 없어 아무 조치도 하지 않았습니다. 현재 {bright} 편입니다.",
    ],
}
# 착용 센서가 끊긴 장면이면 낙상 규칙(id 가 fall_ 로 시작) 보고 끝에 붙임
WEARABLE_LOST_TEXT = "웨어러블 연결은 끊긴 상태입니다."

# 상태 보고의 조도 문장 후보. {light}=조도 숫자, {bright_state}="밝습니다"/"어둡습니다"
STATUS_LIGHT_TEXTS = ["주변은 {bright_state}.", "조도는 {light}이고 주변은 {bright_state}."]


# [메시지 만들기] 행에 들어가는 메시지 모양 (dataset/llm/README.md 의 형식).
# check_dataset 이 이 함수들을 가져다 써서 "생성기와 같은 모양인지" 비교한다.
def system_message() -> Json:
    return {"role": "system", "content": SYSTEM_PROMPT}


def user_message(text: str) -> Json:
    return {"role": "user", "content": text}


def call_message(name: str, arguments: Json) -> Json:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": name, "arguments": arguments}}],
    }


def tool_message(name: str, result: Json) -> Json:
    return {"role": "tool", "name": name, "content": json.dumps(result, ensure_ascii=False)}


def say_message(text: str) -> Json:
    return {"role": "assistant", "content": text}


# 호출 하나 -> 가짜 도구 결과. 실제 장치 대신 정책에서 결과를 만들어 준다.
#   notify -> {"ok": True, "level": 정책 notify_levels[사유]}, set_led -> {"ok": True, "mode": ..},
#   sound_buzzer -> {"ok": True, "pattern": ..}
# 주의: check_dataset 이 이 함수로 "결과가 맞는지" 검사하므로, 여기를 잘못 고치면 생성기와 검사기가 같이 틀려서
#       검사를 통과해 버린다. 그래서 결과 모양은 tests/test_dataset.py 가 리터럴로 따로 지킨다.
def tool_result(call: Json, policy: Json) -> Json:
    name, arguments = call["name"], call["arguments"]
    if name == "notify":
        return {"ok": True, "level": policy["notify_levels"][arguments["reason"]]}
    if name == "set_led":
        return {"ok": True, "mode": arguments["mode"]}
    return {"ok": True, "pattern": arguments["pattern"]}


# eval 과 비교하려고 문장을 정규화: 소문자로, 공백을 모두 지우고, 끝의 ?!. 를 뗀다.
# 예: "전등 좀 꺼 줄래?" -> "전등좀꺼줄래"  ("전등좀 꺼줄래!" 도 같은 값)
def norm(text: str) -> str:
    return "".join(text.lower().split()).rstrip("?!.")


# 정규화한 문장과 SIMILARITY_THRESHOLD 이상 비슷한 후보 하나를 돌려준다 (없으면 None).
# 이유: 같은 문장뿐 아니라 어미만 다른 문장이 train 에 있어도, eval 점수가 외운 문장 덕에 부풀기 때문.
def most_similar(sentence: str, candidates: Iterable[str]) -> str | None:
    for candidate in candidates:
        if SequenceMatcher(None, sentence, candidate).ratio() >= SIMILARITY_THRESHOLD:
            return candidate
    return None


# 장면 dict -> 비교용 문자열. 키 순서가 달라도 같은 장면이면 같은 문자열이 된다.
def scene_key(scene: Json) -> str:
    return json.dumps(scene, sort_keys=True, ensure_ascii=False)


# [장면 만들기] 장면 하나를 무작위로 만든다. 결과는 항상 tools.check_policy.valid_scene 을 통과해야 한다.
#   - fall_state 를 먼저 정하고 거기에 맞춰 people·posture 를 고른다 (모순 방지.
#     예: recovered 면 standing/sitting 또는 사람 없음, fallen 이고 사람이 있으면 대개 lying)
#   - lying_s 는 누운(fallen 이면 쓰러진 뒤) 시간 구간 3개(문턱 미만 / short~long / long 이상)를
#     골고루 뽑는다. (문턱값은 정책에서 읽음)
#   - confident, lying_level, is_dark 는 코드가 문턱값으로 계산해서 넣는 필드라 직접 정하지 않는다.
# 규칙이 읽지 않는 필드(people, action, conf, duration_s, lying_s, light, impact, imu_lying, wearable_ok)도
# 유효한 범위에서 무작위로 섞는다.
# 이유: 규칙에 필요한 필드만 고정된 장면만 보면, 모델이 "impact=true 면 낙상" 같은 엉뚱한 지름길을 배울 수 있다.
def random_scene(rng: random.Random, policy: Json) -> Json:
    t = policy["scene_thresholds"]
    fall_state = rng.choices(["none", "fallen", "recovered"], [4, 4.5, 2])[0]
    # 착용 센서: 20%는 끊김(impact, imu_lying 은 False). 누움은 fallen 일 때 더 자주
    wearable_ok = rng.random() < 0.8
    impact = wearable_ok and rng.random() < 0.3
    imu_lying = wearable_ok and rng.random() < (0.7 if fall_state == "fallen" else 0.15)
    if fall_state == "recovered":
        people = rng.choice([0, 1, 1, 1, 2, 3])
        posture = rng.choice(["standing", "sitting"]) if people else "none"
        # 카메라 밖에서 일어난 것으로 치려면 착용 센서가 누움이 아니어야 함
        imu_lying = imu_lying and people > 0
    elif fall_state == "fallen":
        people = rng.choice([0, 1, 1, 1, 2, 3])
        posture = "lying" if people else "none"
        # 카메라 밖 낙상은 연결돼 있으면 누움. 가끔(10%) 센서는 누움인데 카메라엔 서/앉은 사람(방문자)
        if not people:
            imu_lying = wearable_ok
        elif imu_lying and rng.random() < 0.1:
            posture = rng.choice(["standing", "sitting"])
    else:
        people = rng.choice([0, 1, 1, 1, 2, 2, 3])
        posture = rng.choice(["standing", "standing", "sitting", "lying"]) if people else "none"
    lying_s = 0.0
    if fall_state == "fallen" or posture == "lying":
        low, high = rng.choice(
            [
                (0, t["lying_short_s"]),
                (t["lying_short_s"], t["lying_long_s"]),
                (t["lying_long_s"], 30),
            ]
        )
        lying_s = round(rng.uniform(low, high), 1)
    lying_level = _lying_level(lying_s, t)
    # 흔들어 응답은 쓰러지고 short 이상 지난 장면에만 (끊긴 뒤에도 남을 수 있어 wearable_ok 와 무관)
    ack = fall_state == "fallen" and lying_level != "none" and rng.random() < 0.35
    action, duration_s = "normal", 0.0
    if people and rng.random() < 0.3:
        action, duration_s = "fall", round(rng.uniform(0.2, 6), 1)
    conf = round(rng.random(), 2)
    if rng.random() < 0.4:
        light = rng.randint(0, t["dark_below"] - 1)
    else:
        light = rng.randint(t["dark_below"], 1023)
    return {
        "people": people,
        "action": action,
        "conf": conf,
        "confident": conf >= t["confident_conf"],
        "duration_s": duration_s,
        "posture": posture,
        "lying_s": lying_s,
        "lying_level": lying_level,
        "fall_state": fall_state,
        "light": light,
        "is_dark": light < t["dark_below"],
        "loud": rng.random() < 0.4,
        "impact": impact,
        "imu_lying": imu_lying,
        "wearable_ok": wearable_ok,
        "ack": ack,
    }


# 원하는 규칙(rule_id)이 나올 때까지 장면을 다시 뽑는다 (rejection sampling).
# 규칙 조건을 거꾸로 풀어 장면을 만들지 않고, 정책의 match_rule 로 "처음 맞는 규칙"이 rule_id 인지만 본다.
#   -> 규칙 순서(우선순위)가 바뀌어도 이 함수는 고칠 필요가 없고, 정책과 어긋날 일이 없다.
# 주의: 절대 선택되지 않는 규칙이면 영원히 끝나지 않는다. (가려진 규칙은 tools.check_policy 가 미리 막는다)
def scene_for_rule(rng: random.Random, policy: Json, rule_id: str) -> Json:
    while True:
        scene = random_scene(rng, policy)
        if match_rule(scene, policy)["id"] == rule_id:
            return scene


# 정답 호출 목록 -> [호출 메시지, 도구 결과 메시지, ...]. 호출 하나마다 한 쌍.
# 한 번에 도구 하나만 부르고 결과를 본 뒤 다음으로 가는 흐름이라 쌍으로 만든다.
def call_steps(calls: list[Json], policy: Json) -> list[Json]:
    steps: list[Json] = []
    for call in calls:
        steps += [
            call_message(call["name"], call["arguments"]),
            tool_message(call["name"], tool_result(call, policy)),
        ]
    return steps


# 이벤트 보고 문장: 규칙 id 의 문장 후보 중 하나를 골라 장면 값으로 채운다.
# (문장 틀이 쓰지 않는 값이 fields 에 있어도 str.format 은 문제없다)
def event_report(rng: random.Random, rule_id: str, scene: Json) -> str:
    people = scene["people"]
    fields = {
        "lying_s": scene["lying_s"],
        "where": "" if people else "카메라 밖에서 ",
        "bright": "어두운" if scene["is_dark"] else "밝은",
        "people_text": f"사람 {people}명이 보이는" if people else "사람이 보이지 않는",
    }
    report = rng.choice(REPORTS[rule_id]).format(**fields)
    lost = rule_id.startswith("fall_") and not scene["wearable_ok"]
    return f"{report} {WEARABLE_LOST_TEXT}" if lost else report


# 상태 질문의 답: 장면에서 읽히는 사실만 문장으로 이어 붙인다. (없는 사실은 말하지 않음)
# 예: "사람 2명이 보입니다. 넘어지는 동작이 감지되었습니다. 조도는 800이고 주변은 밝습니다. 조용합니다."
def status_report(rng: random.Random, scene: Json) -> str:
    sentences = [
        "사람이 보이지 않습니다."
        if scene["people"] == 0
        else f"사람 {scene['people']}명이 보입니다."
    ]
    if scene["action"] == "fall":
        sentences.append("넘어지는 동작이 감지되었습니다.")
    if scene["fall_state"] == "fallen":
        where = "" if scene["people"] else "카메라 밖에서 "
        sentences.append(f"{where}쓰러진 지 {scene['lying_s']:g}초 지났습니다.")
        if scene["ack"]:
            sentences.append("착용자가 괜찮다고 응답했습니다.")
    elif scene["fall_state"] == "recovered":
        sentences.append("쓰러졌던 사람이 일어났습니다.")
    elif scene["posture"] == "lying":
        sentences.append("누워 있는 사람이 있습니다.")
    sentences.append(
        rng.choice(STATUS_LIGHT_TEXTS).format(
            bright_state="어둡습니다" if scene["is_dark"] else "밝습니다", light=scene["light"]
        )
    )
    sentences.append("큰 소리가 있었습니다." if scene["loud"] else "조용합니다.")
    if not scene["wearable_ok"]:
        sentences.append("웨어러블 연결이 끊겼습니다.")
    elif scene["impact"]:
        sentences.append("허리 센서에 충격이 있었습니다.")
    elif scene["imu_lying"]:
        sentences.append("허리 센서는 누운 자세입니다.")
    if rng.random() < 0.3:
        sentences[0] = "지금은 " + sentences[0]
    return " ".join(sentences)


# 이벤트 에피소드 전체(끝까지): user -> get_scene 호출/결과 -> 규칙의 호출들 -> 보고 문장.
# (전체를 만든 뒤 build_rows 가 cut_episode 로 한 단계에서 자른다)
def event_messages(rng: random.Random, policy: Json, rule_id: str) -> list[Json]:
    scene = scene_for_rule(rng, policy, rule_id)
    rule = match_rule(scene, policy)
    return [
        user_message(EVENT_USER),
        call_message("get_scene", {}),
        tool_message("get_scene", scene),
        *call_steps(rule["calls"], policy),
        say_message(event_report(rng, rule_id, scene)),
    ]


# 명령 문장 하나. EXAMPLE_PROBABILITY 확률로 정책의 예시를 그대로, 아니면 조각을 조합한다.
def command_text(rng: random.Random, policy: Json, command_id: str) -> str:
    if rng.random() < EXAMPLE_PROBABILITY:
        examples = next(c["examples"] for c in policy["commands"] if c["id"] == command_id)
        return rng.choice(examples)
    if command_id == "alarm_off" and rng.random() < GUARDIAN_PROBABILITY:
        return rng.choice(GUARDIAN_ALARM_TEXTS)
    if command_id == "alarm_off":
        prefix, target = rng.choice(ALARM_PREFIXES), rng.choice(ALARM_TARGETS)
        ending = rng.choice(OFF_ENDINGS + STOP_ENDINGS)
    elif command_id == "buzzer_off":
        prefix, target = rng.choice(BUZZER_PREFIXES), rng.choice(BUZZER_TARGETS)
        ending = rng.choice(OFF_ENDINGS + STOP_ENDINGS + BUZZER_ENDINGS)
    else:
        prefix, target = rng.choice(LED_PREFIXES), rng.choice(LED_TARGETS)
        ending = rng.choice(OFF_ENDINGS + LED_ENDINGS)
    return f"{prefix}{target} {rng.choice(MIDDLES)}{ending}"


# 명령 에피소드 전체: user -> 명령의 호출들 -> 보고 문장. 정답 호출은 정책 commands 에서 가져온다.
def command_messages(rng: random.Random, policy: Json) -> list[Json]:
    command_id = rng.choices(list(COMMAND_WEIGHTS), list(COMMAND_WEIGHTS.values()))[0]
    command = next(c for c in policy["commands"] if c["id"] == command_id)
    return [
        user_message(command_text(rng, policy, command_id)),
        *call_steps(command["calls"], policy),
        say_message(rng.choice(COMMAND_REPLIES[command_id])),
    ]


# 상태 질문 에피소드 전체: user -> get_scene 호출/결과 -> 장면 설명.
# 장면은 규칙별로 골고루 뽑아(scene_for_rule) 정상·이상 장면을 모두 설명해 보게 한다.
def status_messages(rng: random.Random, policy: Json) -> list[Json]:
    rule_id = rng.choice([rule["id"] for rule in policy["scene_rules"]])
    scene = scene_for_rule(rng, policy, rule_id)
    return [
        user_message(rng.choice(STATUS_TEXTS)),
        call_message("get_scene", {}),
        tool_message("get_scene", scene),
        say_message(status_report(rng, scene)),
    ]


# 도구 없이 답하는 에피소드: user -> 문장. assistant 메시지가 하나뿐이라 자르지 않는다 (build_rows 참고).
# 그룹별 가중치는 합이 100. 장치에 없는 기능(appliance 20 + unsupported 33)을 가장 많이 둔 이유:
# 모델이 없는 기능에 도구를 지어내 부르지 않게 하려고.
def no_tool_messages(rng: random.Random) -> list[Json]:
    group = rng.choices(
        ["hello", "thanks", "other", "capability", "appliance", "unsupported"],
        [12, 10, 10, 15, 20, 33],
    )[0]
    if group == "hello":
        text, replies = rng.choice(GREETINGS_HELLO), HELLO_REPLIES
    elif group == "thanks":
        text, replies = rng.choice(GREETINGS_THANKS), THANKS_REPLIES
    elif group == "other":
        text, replies = rng.choice(GREETINGS_OTHER), OTHER_REPLIES
    elif group == "capability":
        text, replies = rng.choice(CAPABILITY_TEXTS), CAPABILITY_REPLIES
    elif group == "appliance":
        text = f"{rng.choice(APPLIANCES)} {rng.choice(APPLIANCE_VERBS)}"
        replies = UNSUPPORTED_REPLIES
    else:
        text, replies = rng.choice(UNSUPPORTED_TEXTS), UNSUPPORTED_REPLIES
    return [user_message(text), say_message(rng.choice(replies))]


# [단계별 자르기] 에피소드 하나 -> assistant 메시지에서 끝나도록 자른 앞부분 하나.
# 왜 자르나: 강의 노트북은 chat template 에 행 전체를 넣고 마지막 assistant 메시지에만 loss 를 건다.
#   "notify -> set_led -> sound_buzzer -> 보고" 를 한 행에 다 넣으면 마지막 보고 문장만 배운다.
#   그래서 이벤트 하나를 단계마다 "그 단계까지 자른 행"으로 만들어야 각 호출을 배운다.
#   단계는 하나를 무작위로 골라 행 하나를 낸다. 행끼리는 서로 독립이고, 마지막 메시지가 그 행의 정답이다.
# 예: [user, get_scene 호출, 결과, notify 호출, notify 결과, set_led 호출, 결과, ..., 보고 문장] 이면
#     assistant 위치 = 1, 3, 5, ... 이고, first_cut=3 이면 3 이후(notify 호출부터 보고 문장까지) 중 하나에서 자름
# first_cut: 이 위치 이후의 assistant 메시지만 자를 후보로 본다.
#   event=3: get_scene 결과(장면)까지는 항상 남긴다. 장면이 행에 없으면 eval 과 겹침을 볼 수 없고
#            check_dataset 도 장면으로 정답 호출을 계산할 수 없다.
#   command, status=1: 첫 assistant 메시지(호출 또는 문장)부터 후보.
def cut_episode(rng: random.Random, messages: list[Json], first_cut: int) -> list[Json]:
    cuts = [i for i, m in enumerate(messages) if m["role"] == "assistant" and i >= first_cut]
    return messages[: rng.choice(cuts) + 1]


# eval_set.jsonl -> (겹치면 안 되는 문장 집합, 겹치면 안 되는 장면 집합).
#   event 문항: user 문장이 전부 같으므로, get_scene 결과(messages[2])의 장면을 쓴다.
#   그 밖: 첫 user 문장을 norm 해서 쓴다.
# eval 문항에는 system 메시지가 없어서(평가 로더가 붙임) messages[0] 이 user 다.
def load_eval_filters(path: Path) -> tuple[set[str], set[str]]:
    sentences: set[str] = set()
    scenes: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        messages = json.loads(line)["messages"]
        if messages[0]["content"] == EVENT_USER:
            scenes.add(scene_key(json.loads(messages[2]["content"])))
        else:
            sentences.add(norm(messages[0]["content"]))
    return sentences, scenes


# [행 만들기] n 행을 종류별 비율대로 만든다. 돌려주는 값: (행들, 종류별 개수, event 규칙별 개수, 버린 개수)
#   - 종류별 목표 개수를 먼저 정하고, 채울 때까지 반복한다.
#   - event 의 규칙은 가중치로 뽑는다: 호출이 있는 규칙 2, 호출이 없는 규칙(fall_wait, normal) 1.
#     (호출 없는 규칙은 오탐에 경보를 울리지 않는 것을 배우게 하려는 행이라 절반 비중)
#   - eval 과 겹치면 그 행은 버리고 다시 뽑는다 (skipped 로 센다). 버린 만큼 더 뽑으므로 행 수는 항상 n.
#     왜 버리나: train 에 eval 과 같거나 비슷한 문장·장면이 있으면, 모델이 일반화한 게 아니라 외운 것으로도
#     점수가 나와서 평가를 믿을 수 없다. event 는 같은 장면, 나머지는 유사도 SIMILARITY_THRESHOLD 이상이 겹침.
#   - 마지막에 rows 를 섞는다. 안 섞으면 종류별로 몰려서 쌓인다.
# eval 파일을 고치면 버려지는 행이 달라지므로 train 도 다시 만들어야 겹침이 없다.
def build_rows(
    n: int, seed: int, policy: Json, eval_sentences: set[str], eval_scenes: set[str]
) -> tuple[list[Json], Counter[str], Counter[str], int]:
    # 난수는 이 rng 하나만 쓴다 (seed 가 같으면 결과가 같음). 호출 순서를 바꾸면 결과도 달라진다.
    rng = random.Random(seed)
    # 종류별 목표 개수. no_tool 은 반올림 오차까지 흡수하도록 나머지로 계산해서 합이 항상 n.
    counts = {kind: round(n * ratio) for kind, ratio in KIND_RATIOS.items()}
    counts["no_tool"] = n - sum(counts.values())
    rule_ids = [rule["id"] for rule in policy["scene_rules"]]
    rule_weights = [1 if not rule["calls"] else 2 for rule in policy["scene_rules"]]
    rows: list[Json] = []
    rule_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()
    # 아래 반복: 종류마다 목표를 채울 때까지 에피소드를 만들어 보고, eval 과 겹치면 버린다.
    skipped = 0
    for kind in KINDS:
        while kind_counts[kind] < counts[kind]:
            rule_id = ""
            if kind == "event":
                rule_id = rng.choices(rule_ids, rule_weights)[0]
                # event: 에피소드를 끝까지 만든 뒤 한 단계에서 자름 (3 = get_scene 결과는 남김)
                messages = cut_episode(rng, event_messages(rng, policy, rule_id), 3)
            elif kind == "command":
                messages = cut_episode(rng, command_messages(rng, policy), 1)
            elif kind == "status":
                messages = cut_episode(rng, status_messages(rng, policy), 1)
            else:
                messages = no_tool_messages(rng)
            if kind == "event":
                # event: get_scene 결과(messages[2], 아직 system 을 붙이기 전이라 index 2)의 장면이 eval 과 같은지
                overlapped = scene_key(json.loads(messages[2]["content"])) in eval_scenes
            else:
                # 그 밖: 첫 user 문장이 eval 문장과 비슷한지
                overlapped = most_similar(norm(messages[0]["content"]), eval_sentences) is not None
            if overlapped:
                skipped += 1
                continue
            # system 메시지는 여기서 한 번만 붙인다 (모든 행이 같은 SYSTEM_PROMPT)
            rows.append({"messages": [system_message(), *messages]})
            kind_counts[kind] += 1
            if kind == "event":
                rule_counts[rule_id] += 1
    rng.shuffle(rows)
    return rows, kind_counts, rule_counts, skipped


# 명령줄 진입점. 만든 뒤 종류별·규칙별 개수와 eval 때문에 버린 개수를 찍는다. 항상 0 을 돌려준다.
# eval 파일이 없으면 겹침 제외 없이 만든다 (처음 만들 때용). 그래도 check_dataset 은 eval 이 없으면 실패한다.
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=845)
    parser.add_argument("--out", type=Path, default=Path("dataset/llm/train.jsonl"))
    parser.add_argument("--eval", type=Path, default=Path("dataset/llm/eval_set.jsonl"))
    args = parser.parse_args(argv)
    _, _, policy = load_all()
    eval_sentences: set[str] = set()
    eval_scenes: set[str] = set()
    if args.eval.exists():
        eval_sentences, eval_scenes = load_eval_filters(args.eval)
    else:
        print(f"eval 파일이 없어 겹침 제외 없이 진행합니다: {args.eval}")
    rows, kind_counts, rule_counts, skipped = build_rows(
        args.n, args.seed, policy, eval_sentences, eval_scenes
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    # 서로 다른 user 문장 수: 같은 문장만 반복되지 않는지 눈으로 보는 용도 (이벤트는 문장이 하나라 1로 센다)
    users = {row["messages"][1]["content"] for row in rows}
    kinds = ", ".join(f"{kind} {kind_counts[kind]}" for kind in KINDS)
    print(
        f"{args.out}: {len(rows)}행 ({kinds} / 서로 다른 사용자 문장 {len(users)}개 / "
        f"eval과 겹쳐 제외 {skipped}개)"
    )
    rules = ", ".join(f"{rule['id']} {rule_counts[rule['id']]}" for rule in policy["scene_rules"])
    print(f"event 규칙별: {rules}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
