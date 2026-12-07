"""조각 2: serial_link를 보드 없이 검증 (FakeArduino + 가짜 시리얼)."""
import json
from pathlib import Path

import pytest

from agent import serial_link as m


def tool_enum(name, prop):
    tools = json.loads(Path("tools/schema.json").read_text(encoding="utf-8"))
    fn = next(t["function"] for t in tools if t["function"]["name"] == name)
    return set(fn["parameters"]["properties"][prop]["enum"])


def test_modes_match_tool_schema():
    assert set(m.LED_MODES) == tool_enum("set_led", "mode")
    assert set(m.BUZZ_PATTERNS) == tool_enum("sound_buzzer", "pattern")


def test_commands_on_the_wire():
    f = m.FakeArduino()
    assert f.set_led("blink_fast") == "ACK LED BLINK_FAST"
    assert f.sound_buzzer("siren") == "ACK BUZZ SIREN"
    assert f.sent == ["LED BLINK_FAST", "BUZZ SIREN"]
    assert (f.led, f.buzz) == ("BLINK_FAST", "SIREN")


def test_bad_argument_is_not_sent():
    f = m.FakeArduino()
    with pytest.raises(ValueError):
        f.set_led("rainbow")
    with pytest.raises(ValueError):
        f.sound_buzzer("SIREN")   # 도구 인자는 소문자
    assert f.sent == []


def test_err_reply_raises():
    f = m.FakeArduino()
    f._send = lambda line: f"ERR {line}"
    with pytest.raises(RuntimeError):
        f.set_led("on")


def test_loud_is_latched_until_read():
    f = m.FakeArduino()
    assert f.read()["loud"] is False
    f.clap()
    assert f.read()["loud"] is True
    assert f.read()["loud"] is False


def test_dark_hysteresis():
    f = m.FakeArduino(raw_light=600)
    assert f.read()["is_dark"] is False
    f.raw_light = m.DARK_BELOW - 100
    states = [f.read()["is_dark"] for _ in range(m.LIGHT_WINDOW)]
    assert states[-1] is True
    f.light.buf.clear()
    f.raw_light = m.DARK_BELOW + m.DARK_MARGIN // 2   # 경계 근처: 아직 어두움 유지
    assert f.read() == {"light": f.raw_light, "is_dark": True, "loud": False}
    f.light.buf.clear()
    f.raw_light = m.DARK_BELOW + m.DARK_MARGIN
    assert f.read()["is_dark"] is False


class FakeSerial:
    def __init__(self, lines):
        self.lines = [line.encode() for line in lines]
        self.written = b""

    def write(self, b):
        self.written += b

    def readline(self):
        return self.lines.pop(0) if self.lines else b""


def test_real_driver_skips_noise_lines():
    ser = FakeSerial(["READY\r\n", "ACK LED ON\r\n"])
    assert m.Arduino(ser=ser).set_led("on") == "ACK LED ON"
    assert ser.written == b"LED ON\n"


def test_real_driver_times_out():
    with pytest.raises(TimeoutError):
        m.Arduino(ser=FakeSerial([])).read()
