# 경보 정책 검사기: tools/ 의 JSON 세 개(schema, scene_schema, alarm_policy)와
# docs/alarm-policy.md 가 서로 어긋나지 않는지 확인한다. (정책을 고친 뒤 꼭 돌릴 것)
# 장면 규칙 매칭(match_rule), 장면 일관성 검사(valid_scene) 같은 정책 함수도 여기 있고,
# 뒤 조각(평가 채점·이벤트 루프)이 이 함수들을 가져다 쓴다.
#
# 실행
#   python -m tools.check_policy              # 통과하면 "OK: ..." 한 줄, 실패하면 오류 목록 + 종료코드 1
#   python -m tools.check_policy --root <폴더>  # 다른 폴더의 tools/, docs/ 를 검사 (테스트용)
import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

Json = dict[str, Any]

# 한 규칙·명령 안에서 함수를 부르는 순서 (문서 "호출 규칙"). notify 가 set_led·sound_buzzer 보다 먼저.
# notify(reason)가 먼저인 이유: LLM의 판단은 사유 고르기 한 번이고, 뒤의 LED·부저는 그 사유를 따라 쓰기만 하면 된다.
#   (작은 모델이 턴마다 따로 판단하다 blink_fast + short 처럼 단계가 섞이는 것을 막는다)
# 순서가 고정이라 정답 호출 목록이 하나로 정해지고, 평가에서 목록 전체를 그대로 비교할 수 있다.
# 있는 것만 이 상대 순서를 지키면 된다. 예: [notify, sound_buzzer] 는 OK
CALL_ORDER = ["get_scene", "notify", "set_led", "sound_buzzer"]
# 알림 수준. 왼쪽이 낮고 오른쪽이 높다. ("none"은 notify 자체가 없을 때라 여기엔 없음)
NOTIFY_LEVELS = ["info", "warning", "emergency"]


# [파일 읽기]
# root 아래 tools/ 의 JSON 세 개 -> (도구 목록, 장면 스키마, 정책)
def load_all(root: Path = Path(".")) -> tuple[list[Json], Json, Json]:
    folder = root / "tools"
    tools = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
    scene_schema = json.loads((folder / "scene_schema.json").read_text(encoding="utf-8"))
    policy = json.loads((folder / "alarm_policy.json").read_text(encoding="utf-8"))
    return tools, scene_schema, policy


# [장면 규칙 매칭]
# when 조건이 장면에 맞는지. 비교 방법은 딱 두 가지뿐이다.
#   {"loud": True}                     -> 값이 같아야 함
#   {"lying_level": {"in": ["short", "long"]}} -> 목록 안에 있으면 됨
# 숫자 비교(>=, <)는 일부러 없다. 숫자는 코드가 미리 단계 필드(confident, lying_level,
# is_dark)로 바꿔서 주기 때문에, 규칙은 사람이 읽기 쉬운 이름만 비교하면 된다.
# when 이 {} 이면 for 가 돌지 않아 항상 True (마지막 "normal" 무조건 규칙)
def _matches(when: Json, scene: Json) -> bool:
    for field, want in when.items():
        got = scene.get(field)
        if isinstance(want, dict):
            if got not in want["in"]:
                return False
        elif got != want:
            return False
    return True


# 장면 하나 -> 처음으로 맞는 규칙 하나. scene_rules 는 위에서부터 보고 첫 번째만 쓴다
# (그래서 규칙 순서가 곧 우선순위. 예: fall_wait 는 dark_noise 보다 앞에 있어야 한다)
def match_rule(scene: Json, policy: Json) -> Json:
    for rule in policy["scene_rules"]:
        if _matches(rule["when"], scene):
            return rule
    # 마지막이 무조건 규칙이라 정상 정책이면 여기까지 안 온다 (_check_unconditional_last 가 보장)
    raise ValueError("맞는 장면 규칙이 없습니다")


# 규칙 -> 경보 수준("info"/"warning"/"emergency"), notify 가 없으면 "none"
# 수준은 규칙의 첫 notify 사유(reason)를 notify_levels 표에서 찾아 정한다.
# 예: fall_check 규칙의 notify reason 은 "fall_check" -> notify_levels["fall_check"] = "warning"
def rule_level(rule: Json, policy: Json) -> str:
    for call in rule["calls"]:
        if call["name"] == "notify":
            return policy["notify_levels"][call["arguments"]["reason"]]
    return "none"


# 사람별 장면 목록 -> 그중 쓸 장면 하나 (빈 목록이면 ValueError)
# 고르는 기준: ① 걸린 규칙의 경보 수준이 높은 쪽 ② 같으면 규칙 목록에서 앞선 규칙 ③ 그래도 같으면 먼저 나온 장면
# (왜 "가장 앞 규칙"만 보지 않나: 한 사람이 막 쓰러져 fall_wait(호출 없음)에 걸리면,
#  다른 사람의 dark_noise(info)가 가려져 알림이 안 나간다)
# 예: A=fall_wait(none), B=dark_noise(info) -> B 의 장면
def pick_scene(scenes: list[Json], policy: Json) -> Json:
    if not scenes:
        raise ValueError("장면 목록이 비어 있습니다")
    levels = ["none", *NOTIFY_LEVELS]
    rule_ids = [rule["id"] for rule in policy["scene_rules"]]

    def priority(scene: Json) -> tuple[int, int]:
        rule = match_rule(scene, policy)
        # 수준은 높을수록, 규칙 위치는 앞일수록 좋으므로 수준에 -를 붙여 작은 쪽이 우선
        return -levels.index(rule_level(rule, policy)), rule_ids.index(rule["id"])

    # min 은 값이 같으면 먼저 나온 것을 돌려준다
    return min(scenes, key=priority)


# [장면 일관성]
# 누운 시간(초) -> 단계. 예: 문턱이 3초/10초일 때  2 -> "none", 5 -> "short", 12 -> "long"
# 경계값 포함 (>=): 정확히 3초면 "short"
def _lying_level(lying_s: float, thresholds: Json) -> str:
    if lying_s >= thresholds["lying_long_s"]:
        return "long"
    if lying_s >= thresholds["lying_short_s"]:
        return "short"
    return "none"


# 장면이 서로 모순되지 않는지 검사 -> 오류 문장 목록 (비어 있으면 정상)
# 스키마(필드 이름·타입)부터 보고, 스키마가 틀리면 뒤쪽 검사는 KeyError 날 수 있어서 바로 돌려준다.
def valid_scene(scene: Json, scene_schema: Json, policy: Json) -> list[str]:
    errors = [e.message for e in Draft202012Validator(scene_schema).iter_errors(scene)]
    if errors:
        return errors
    t = policy["scene_thresholds"]
    # 사람이 없으면 동작·자세도 없다
    if scene["people"] == 0 and (scene["action"] != "normal" or scene["posture"] != "none"):
        errors.append("people가 0이면 action은 normal, posture는 none이어야 합니다")
    # 착용 센서가 끊기면 센서 값이 있을 수 없음 (ack 는 이미 판정된 값이라 남아도 됨)
    if not scene["wearable_ok"] and (scene["impact"] or scene["imu_lying"]):
        errors.append("wearable_ok가 false이면 impact, imu_lying은 false여야 합니다")
    # 응답은 쓰러지고 3초(short) 이상 지난 낙상에서만 인정
    if scene["ack"] and (scene["fall_state"] != "fallen" or scene["lying_level"] == "none"):
        errors.append("ack가 true이면 fall_state는 fallen, lying_level은 none이 아니어야 합니다")
    # 쓰러진 상태인데 누워 있지 않으면 모순. 단, 사람을 놓친 경우(people 0)와
    # 착용 센서가 누움인 경우는 허용한다
    if (
        scene["fall_state"] == "fallen"
        and scene["posture"] != "lying"
        and scene["people"] != 0
        and not scene["imu_lying"]
    ):
        errors.append(
            "fall_state가 fallen이면 posture lying, people 0, imu_lying 중 하나여야 합니다"
        )
    # 일어남: 카메라에 서거나 앉은 게 보임, 또는 카메라 밖이고 착용 센서도 누움이 아님
    if (
        scene["fall_state"] == "recovered"
        and scene["posture"] not in ("standing", "sitting")
        and (scene["people"] != 0 or scene["imu_lying"])
    ):
        errors.append(
            "fall_state가 recovered이면 posture는 standing 또는 sitting이거나, "
            "people 0이고 imu_lying이 false여야 합니다"
        )
    # fallen 의 lying_s 는 쓰러진 뒤 지난 초라서 서 있어도 0이 아닐 수 있음
    if (
        scene["posture"] in ("standing", "sitting")
        and scene["fall_state"] != "fallen"
        and scene["lying_s"] != 0
    ):
        errors.append("posture가 standing 또는 sitting이면 lying_s는 0이어야 합니다")
    # 아래 셋은 코드가 문턱값으로 계산해서 채우는 필드라, 장면에 적힌 값이 계산값과 같은지 본다
    if scene["lying_level"] != _lying_level(scene["lying_s"], t):
        errors.append("lying_level이 lying_s와 맞지 않습니다")
    if scene["is_dark"] != (scene["light"] < t["dark_below"]):
        errors.append("is_dark가 light와 맞지 않습니다")
    if scene["confident"] != (scene["conf"] >= t["confident_conf"]):
        errors.append("confident가 conf와 맞지 않습니다")
    return errors


# [호출 목록 접두어 검사]
# 지금까지 부른 호출 목록이 정책이 허용하는 어떤 정답의 "앞부분"인지.
# 쓰임: 조각 10(가짜 도구 결과로 끝까지 돌려 채점)과 조각 13에서, 진행 중인 호출 목록이
#       정책과 어긋나지 않는지 볼 때 쓴다. 호출이 다 끝나기 전에도 어긋남을 알 수 있다.
# 정답 후보 =
#   - 사용자 명령의 calls
#   - 장면 규칙의 calls (이벤트는 get_scene 호출을 코드가 먼저 넣으므로,
#     get_scene 이 앞에 붙은 것도 후보)
# 예: [get_scene, notify(fall_check)] 는 fall_check 규칙의 앞부분이라 True,
#     [] 는 어떤 후보의 앞부분이기도 해서 True (아직 아무것도 안 부른 상태)
def consistent_prefix(calls_so_far: list[Json], policy: Json) -> bool:
    get_scene = {"name": "get_scene", "arguments": {}}
    candidates = [command["calls"] for command in policy["commands"]]
    for rule in policy["scene_rules"]:
        candidates.append(rule["calls"])
        candidates.append([get_scene, *rule["calls"]])
    n = len(calls_so_far)
    # candidate[:n] 은 후보가 n개보다 짧으면 후보 전체라서, 후보보다 더 많이 부르면 False 가 된다
    return any(calls_so_far == candidate[:n] for candidate in candidates)


# [장면 격자]
# 장면 필드를 몇 개의 대표값으로만 바꿔 가며 가능한 조합을 전부 만들고,
# 그중 valid_scene 을 통과한 것(= 실제로 일어날 수 있는 장면)만 돌려준다.
# 쓰임: "앞 규칙에 가려져 한 번도 선택되지 않는 규칙"을 찾는 _check_hidden_rules 의 입력.
# 열거형 필드(action, posture, fall_state)와 참거짓(loud, impact, imu_lying, wearable_ok, ack)은
# 가능한 값을 전부 훑고,
# 숫자(conf, light, lying_s)는 문턱 양쪽을 대표하는 값만 넣어 조합 수를 줄인다.
def valid_scene_grid(scene_schema: Json, policy: Json) -> list[Json]:
    t = policy["scene_thresholds"]
    props = scene_schema["properties"]
    # 아래 튜플 순서가 for 문의 변수 순서와 같아야 한다
    axes = itertools.product(
        (0, 1),
        props["action"]["enum"],
        (0.0, 1.0),
        props["posture"]["enum"],
        # 누운 시간: none / short / long 이 되는 최소값
        (0, t["lying_short_s"], t["lying_long_s"]),
        props["fall_state"]["enum"],
        # 조도: 0 은 어두움, dark_below 는 딱 경계라서 어둡지 않음
        (0, t["dark_below"]),
        (False, True),
        # impact, imu_lying, wearable_ok, ack
        *[(False, True)] * 4,
    )
    scenes = []
    for people, action, conf, posture, lying_s, fall_state, light, loud, *wearable in axes:
        impact, imu_lying, wearable_ok, ack = wearable
        scene = {
            "people": people,
            "action": action,
            "conf": conf,
            "confident": conf >= t["confident_conf"],
            "duration_s": 0,
            "posture": posture,
            "lying_s": lying_s,
            "lying_level": _lying_level(lying_s, t),
            "fall_state": fall_state,
            "light": light,
            "is_dark": light < t["dark_below"],
            "loud": loud,
            "impact": impact,
            "imu_lying": imu_lying,
            "wearable_ok": wearable_ok,
            "ack": ack,
        }
        # 모순되는 조합(예: 사람 0명인데 fall)은 버린다
        if not valid_scene(scene, scene_schema, policy):
            scenes.append(scene)
    return scenes


# [정책 파일 검사]
# 아래 _check_* 는 오류를 발견하면 errors 목록에 문장을 추가한다 (돌려주는 값은 없음).
# 도구 목록의 형식을 검사하고, 쓸 수 있는 도구만 {함수 이름: parameters 스키마} 로 돌려준다.
# 형식이 틀린 도구는 오류만 남기고 건너뛴다 (뒤 검사가 그 도구를 못 찾으면 "없는 함수"로 한 번 더 걸림)
def _check_tools(tools: list[Json], errors: list[str]) -> dict[str, Json]:
    params: dict[str, Json] = {}
    for i, tool in enumerate(tools):
        function = tool.get("function", {})
        name = function.get("name")
        if (
            tool.get("type") != "function"
            or not name
            or not function.get("description")
            or "parameters" not in function
        ):
            # name 이 없을 수 있어서 그때는 몇 번째 도구인지(i)로 알려 준다
            errors.append(
                f"도구 {name or i}: type, function.name, description, parameters 형식이 아닙니다"
            )
            continue
        if name in params:
            errors.append(f"도구 {name}: 이름이 중복됩니다")
            continue
        # parameters 자체가 올바른 JSON Schema 인지 (예: "type": "banana" 는 걸림)
        try:
            Draft202012Validator.check_schema(function["parameters"])
        except SchemaError as e:
            errors.append(f"도구 {name}: parameters가 유효한 JSON Schema가 아닙니다 ({e.message})")
            continue
        params[name] = function["parameters"]
    return params


# 규칙·명령 하나의 calls 검사. label 은 오류 문장 앞에 붙는 이름 (예: "규칙 fall_check")
#   - 없는 함수를 부르지 않는지
#   - 인자가 그 함수의 parameters 스키마에 맞는지 (enum 밖의 값, 빠진 인자, 남는 인자)
#   - 같은 함수를 두 번 부르지 않는지
#   - CALL_ORDER 순서를 지키는지
def _check_calls(label: str, calls: list[Json], params: dict[str, Json], errors: list[str]) -> None:
    seen: set[str] = set()
    last_index = -1
    for call in calls:
        name = call["name"]
        if name not in params:
            errors.append(f"{label}: 없는 함수 {name}")
            continue
        for e in Draft202012Validator(params[name]).iter_errors(call["arguments"]):
            errors.append(f"{label}: {name} 인자가 맞지 않습니다 ({e.message})")
        if name in seen:
            errors.append(f"{label}: 같은 함수 {name}를 두 번 부릅니다")
        seen.add(name)
        index = CALL_ORDER.index(name)
        # 앞에서 이미 더 뒤 순서의 함수를 불렀으면 순서 위반
        # (예: set_led 다음에 notify). last_index 는 가장 뒤 순서를 기억해 둔다
        if index < last_index:
            errors.append(f"{label}: {name} 호출 순서가 {' → '.join(CALL_ORDER)}와 다릅니다")
        last_index = max(last_index, index)


# notify 도구의 reason(enum)과 정책의 notify_levels 표가 서로 같은 사유를 갖는지,
# 표의 수준 값이 NOTIFY_LEVELS 안에 있는지.
# (사유를 하나 추가하고 수준 표를 안 채우면 rule_level 이 KeyError 가 나므로 미리 막는다)
def _check_notify(params: dict[str, Json], policy: Json, errors: list[str]) -> None:
    levels = policy["notify_levels"]
    if "notify" not in params:
        errors.append("notify: 도구가 없습니다")
    else:
        reasons = set(params["notify"]["properties"]["reason"]["enum"])
        keys = set(levels)
        if reasons != keys:
            errors.append(
                "notify: reason enum과 notify_levels 키가 다릅니다 "
                f"(enum에만 {sorted(reasons - keys)}, notify_levels에만 {sorted(keys - reasons)})"
            )
    for reason, level in levels.items():
        if level not in NOTIFY_LEVELS:
            errors.append(
                f"notify_levels {reason}: 수준 {level}는 {NOTIFY_LEVELS} 중 하나여야 합니다"
            )


# 규칙의 when 이 장면 스키마와 맞는지: 없는 필드를 읽지 않는지, 그 필드에 올 수 없는 값을 쓰지 않는지.
# (오타 하나로 규칙이 영영 안 맞는 것을 막는다. 예: "action": "kick" 은 enum 에 없으므로 오류)
def _check_when(scene_schema: Json, policy: Json, errors: list[str]) -> None:
    props = scene_schema["properties"]
    for rule in policy["scene_rules"]:
        for field, want in rule["when"].items():
            if field not in props:
                errors.append(f"규칙 {rule['id']}: when의 필드 {field}가 장면 스키마에 없습니다")
                continue
            # {"in": [...]} 이면 목록의 값을 하나씩, 아니면 값 하나를 검사
            values = want["in"] if isinstance(want, dict) else [want]
            validator = Draft202012Validator(props[field])
            for value in values:
                if not validator.is_valid(value):
                    errors.append(
                        f"규칙 {rule['id']}: when의 {field}에 올 수 없는 값 {value!r}입니다"
                    )


# 무조건 규칙(when 이 {})은 맨 마지막에 딱 하나여야 한다.
# 중간에 있으면 그 뒤 규칙이 전부 가려지고, 마지막이 조건부면 match_rule 이 실패할 수 있다.
def _check_unconditional_last(policy: Json, errors: list[str]) -> None:
    rules = policy["scene_rules"]
    for i, rule in enumerate(rules):
        is_last = i == len(rules) - 1
        if is_last and rule["when"] != {}:
            errors.append(
                f"규칙 {rule['id']}: 마지막 규칙은 when이 {{}}인 무조건 규칙이어야 합니다"
            )
        if not is_last and rule["when"] == {}:
            errors.append(f"규칙 {rule['id']}: 무조건 규칙은 마지막에만 올 수 있습니다")


# 장면 규칙과 사용자 명령을 합쳐서 id 가 겹치지 않는지 (문서와 평가 문항이 id 로 가리키므로)
def _check_ids(policy: Json, errors: list[str]) -> None:
    counts = Counter(item["id"] for item in policy["scene_rules"] + policy["commands"])
    for item_id, count in counts.items():
        if count > 1:
            errors.append(f"id {item_id}: {count}번 나옵니다")


# 앞선 규칙에 가려져 어떤 장면에서도 선택되지 않는 규칙을 찾는다.
# 가능한 장면(valid_scene_grid)마다 match_rule 과 같은 방식으로 규칙을 골라 보고,
# 한 번도 뽑히지 않은 규칙이 있으면 오류. (규칙 순서를 잘못 바꿨을 때 잡힌다)
# next(..., None) 은 맞는 규칙이 없을 때 None 을 넣는 것 (그런 장면은 뒤 비교에 영향 없음)
def _check_hidden_rules(scene_schema: Json, policy: Json, errors: list[str]) -> None:
    scenes = valid_scene_grid(scene_schema, policy)
    chosen = {
        next((rule["id"] for rule in policy["scene_rules"] if _matches(rule["when"], scene)), None)
        for scene in scenes
    }
    for rule in policy["scene_rules"]:
        if rule["id"] not in chosen:
            errors.append(f"규칙 {rule['id']}: 앞선 규칙에 가려져 한 번도 선택되지 않습니다")


# [전체 검사]
# 세 JSON 과 문서 본문 -> 오류 문장 목록 (비어 있으면 통과)
# docs_text 는 파일 경로가 아니라 이미 읽은 문서 내용이다 (테스트에서 문서를 바꿔 끼워 보려고)
def check(tools: list[Json], scene_schema: Json, policy: Json, docs_text: str) -> list[str]:
    errors: list[str] = []
    params = _check_tools(tools, errors)
    for rule in policy["scene_rules"]:
        _check_calls(f"규칙 {rule['id']}", rule["calls"], params, errors)
    for command in policy["commands"]:
        _check_calls(f"명령 {command['id']}", command["calls"], params, errors)
    _check_notify(params, policy, errors)
    when_errors: list[str] = []
    _check_when(scene_schema, policy, when_errors)
    errors += when_errors
    _check_unconditional_last(policy, errors)
    _check_ids(policy, errors)
    # when 이 잘못됐으면(없는 필드·값) 장면 격자 계산이 의미 없거나 깨질 수 있어서
    # 가려진 규칙 검사는 when 이 멀쩡할 때만 한다
    if not when_errors:
        _check_hidden_rules(scene_schema, policy, errors)
    # 문서에 모든 id 가 `id` (백틱) 모양으로 적혀 있어야 한다. 정책과 문서가 따로 놀지 않게
    for item in policy["scene_rules"] + policy["commands"]:
        if f"`{item['id']}`" not in docs_text:
            errors.append(
                f"id {item['id']}: docs/alarm-policy.md에 `{item['id']}`로 적혀 있지 않습니다"
            )
    return errors


# 명령줄 진입점. 통과하면 요약 한 줄을 찍고 0, 실패하면 오류를 줄마다 찍고 1
# argv 가 None 이면 실제 명령줄 인자를 쓴다 (코드에서 main(["--root", ...]) 처럼 직접 불러도 되게)
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    tools, scene_schema, policy = load_all(args.root)
    docs_text = (args.root / "docs" / "alarm-policy.md").read_text(encoding="utf-8")
    errors = check(tools, scene_schema, policy, docs_text)
    if errors:
        print("\n".join(errors))
        return 1
    scene_count = len(valid_scene_grid(scene_schema, policy))
    print(
        f"OK: 도구 {len(tools)}개, 장면 규칙 {len(policy['scene_rules'])}개, "
        f"명령 {len(policy['commands'])}개, 유효 장면 {scene_count}개 검사"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
