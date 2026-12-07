// home.ino — 조각 2: Arduino Uno (LED · 능동 부저 · 조도 · 소리)
// 강의 led_serial.ino 프로토콜 그대로: 9600 8N1, 줄바꿈으로 끝, 명령마다 ACK / ERR, 부팅 시 READY.
//
//   Jetson → Arduino            Arduino → Jetson
//   LED OFF|ON|BLINK_SLOW|BLINK_FAST   ACK LED <모드>
//   BUZZ OFF|SHORT|SIREN               ACK BUZZ <패턴>
//   READ                               {"light":<0~1023>,"loud":<0|1>}
//   (그 밖)                            ERR <명령>
//
// 깜빡임·부저는 millis()로 돌려 delay() 없이 loop()가 계속 Serial을 받는다.
// loud: 마지막 READ 이후 소리 DO가 한 번이라도 "큰 소리" 레벨이었으면 1 (READ 하면 지움).
// 서보(D9)·스위치(D6)는 쓰지 않는다.

const int LED_PIN = 7;        // D7 → 220 Ω → LED → GND (강의와 같음)
const int LIGHT_PIN = A0;     // CdS 분압 (강의와 같음)
const int SOUND_DO_PIN = 2;   // SZH-EK033 DO (5V 전원)
const int BUZZER_PIN = 8;     // SZH-SDBJ-006 I/O, Low 트리거

// ---- 실물로 확인할 상수 ----
const int LOUD_LEVEL = HIGH;  // 박수 칠 때 DO 레벨. LOW로 나오면 바꾼다
const int BUZZ_ON = LOW;      // Low 트리거: LOW = 울림
const int BUZZ_OFF = HIGH;

// ---- 패턴 (ms) ----
const unsigned long BLINK_SLOW_MS = 1000;   // 반 주기
const unsigned long BLINK_FAST_MS = 150;
const unsigned long SHORT_ON_MS = 150, SHORT_GAP_MS = 100;  // "삑-삑" 두 번 후 끔
const unsigned long SIREN_ON_MS = 400, SIREN_OFF_MS = 200;  // BUZZ OFF까지 반복

enum LedMode { LED_OFF_M, LED_ON_M, LED_SLOW_M, LED_FAST_M };
enum BuzzMode { BUZZ_OFF_M, BUZZ_SHORT_M, BUZZ_SIREN_M };

LedMode ledMode = LED_OFF_M;
BuzzMode buzzMode = BUZZ_OFF_M;
unsigned long ledSince = 0, buzzSince = 0;
bool loudLatched = false;

void setup() {
  digitalWrite(BUZZER_PIN, BUZZ_OFF);  // pinMode보다 먼저: 부팅 직후 LOW로 울리지 않게
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  pinMode(SOUND_DO_PIN, INPUT);
  Serial.begin(9600);
  Serial.setTimeout(50);
  Serial.println("READY");
}

void handleCommand() {
  if (Serial.available() <= 0) return;
  String cmd = Serial.readStringUntil('\n');
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd.startsWith("LED ")) {
    String m = cmd.substring(4);
    if (m == "OFF") ledMode = LED_OFF_M;
    else if (m == "ON") ledMode = LED_ON_M;
    else if (m == "BLINK_SLOW") ledMode = LED_SLOW_M;
    else if (m == "BLINK_FAST") ledMode = LED_FAST_M;
    else { Serial.print("ERR "); Serial.println(cmd); return; }
    ledSince = millis();
    Serial.print("ACK "); Serial.println(cmd);
  } else if (cmd.startsWith("BUZZ ")) {
    String p = cmd.substring(5);
    if (p == "OFF") buzzMode = BUZZ_OFF_M;
    else if (p == "SHORT") buzzMode = BUZZ_SHORT_M;
    else if (p == "SIREN") buzzMode = BUZZ_SIREN_M;
    else { Serial.print("ERR "); Serial.println(cmd); return; }
    buzzSince = millis();
    Serial.print("ACK "); Serial.println(cmd);
  } else if (cmd == "READ") {
    Serial.print("{\"light\":");
    Serial.print(analogRead(LIGHT_PIN));
    Serial.print(",\"loud\":");
    Serial.print(loudLatched ? 1 : 0);
    Serial.println("}");
    loudLatched = false;
  } else {
    Serial.print("ERR "); Serial.println(cmd);
  }
}

void updateLed(unsigned long now) {
  bool on;
  switch (ledMode) {
    case LED_ON_M:   on = true; break;
    case LED_SLOW_M: on = ((now - ledSince) / BLINK_SLOW_MS) % 2 == 0; break;
    case LED_FAST_M: on = ((now - ledSince) / BLINK_FAST_MS) % 2 == 0; break;
    default:         on = false;
  }
  digitalWrite(LED_PIN, on ? HIGH : LOW);
}

void updateBuzzer(unsigned long now) {
  unsigned long t = now - buzzSince;
  bool on = false;
  if (buzzMode == BUZZ_SHORT_M) {
    const unsigned long period = SHORT_ON_MS + SHORT_GAP_MS;
    if (t >= 2 * period) buzzMode = BUZZ_OFF_M;   // 두 번 울리고 스스로 끔
    else on = (t % period) < SHORT_ON_MS;
  } else if (buzzMode == BUZZ_SIREN_M) {
    on = (t % (SIREN_ON_MS + SIREN_OFF_MS)) < SIREN_ON_MS;
  }
  digitalWrite(BUZZER_PIN, on ? BUZZ_ON : BUZZ_OFF);
}

void loop() {
  handleCommand();
  unsigned long now = millis();
  if (digitalRead(SOUND_DO_PIN) == LOUD_LEVEL) loudLatched = true;
  updateLed(now);
  updateBuzzer(now);
}
