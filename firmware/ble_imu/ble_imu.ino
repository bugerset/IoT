// ble_imu.ino — 허리 IMU: 9축 IMU 값을 BLE Notify 로 보내고, LED 는 Write 로 제어받는다
// 15주차 ble_imu.ino(학번 1279) 그대로 + 끊긴 뒤 다시 광고 (Jetson이 끊으면 광고가 멈춰 다시 못 찾던 문제)
// 보드: Arduino Nano 33 BLE  (FQBN: arduino:mbed_nano:nano33ble)
#include <ArduinoBLE.h>

// ★ 보드에 맞게 고친다: 1 = Nano 33 BLE (LSM9DS1), 2 = Nano 33 BLE Rev2 (BMI270 + BMM150)
#define IMU_REV 2
// ★ 자기 학번 끝 4자리로 고친다 (8글자 이내)
#define DEVICE_NAME "N33-1279"

#if IMU_REV == 2
  #include "Arduino_BMI270_BMM150.h"
#else
  #include <Arduino_LSM9DS1.h>
#endif

#define UUID_SERVICE "15a00000-b1e5-4c0d-8f3a-2026ab1e0000"
#define UUID_LED     "15a00001-b1e5-4c0d-8f3a-2026ab1e0000"   // Read | Write , 1 byte
#define UUID_IMU     "15a00002-b1e5-4c0d-8f3a-2026ab1e0000"   // Read | Notify, 20 byte
#define UUID_PERIOD  "15a00003-b1e5-4c0d-8f3a-2026ab1e0000"   // Read | Write , uint16 [ms]

// IMU 패킷 (20 byte, little-endian) — 기본 ATT_MTU 23 에서 한 번에 보낼 수 있는 최대 크기
//   seq  : uint16      보낸 순서 번호 (수신 측에서 손실 확인)
//   v[9] : int16 x 9   ax ay az [0.001 g] , gx gy gz [0.1 dps] , mx my mz [0.1 uT]
struct ImuPacket {
  uint16_t seq;
  int16_t  v[9];
};

BLEService labService(UUID_SERVICE);
BLEByteCharacteristic          ledChar(UUID_LED, BLERead | BLEWrite);
BLECharacteristic              imuChar(UUID_IMU, BLERead | BLENotify, sizeof(ImuPacket), true);
BLEUnsignedShortCharacteristic periodChar(UUID_PERIOD, BLERead | BLEWrite);

float ax, ay, az, gx, gy, gz, mx, my, mz;
uint16_t periodMs = 50;                    // 전송 주기: 50 ms = 20 Hz
uint16_t seq = 0;
unsigned long lastSend = 0;
unsigned long lastAdvCheck = 0;

int16_t toInt16(float x) {                 // 반올림한 뒤 int16 범위로 자른다
  long r = lroundf(x);
  return (int16_t)constrain(r, -32768L, 32767L);
}

void onConnect(BLEDevice central) {
  Serial.print("CONNECT ");
  Serial.println(central.address());
  digitalWrite(LEDB, LOW);                 // 파랑 켜짐 = 연결됨 (RGB LED 는 LOW 가 켜짐)
}

void onDisconnect(BLEDevice central) {
  Serial.print("DISCONNECT ");
  Serial.println(central.address());
  digitalWrite(LEDB, HIGH);
  digitalWrite(LED_BUILTIN, LOW);          // 연결이 끊기면 LED 를 끈다 (fail-safe)
  ledChar.writeValue(0);
  periodMs = 50;                           // 다음 연결은 기본 주기(50 ms)로 시작한다
  periodChar.writeValue(periodMs);
  BLE.advertise();                         // 끊기면 바로 다시 광고 (Jetson 이 다시 찾을 수 있게)
}

void onLedWritten(BLEDevice central, BLECharacteristic characteristic) {
  byte v = ledChar.value();
  digitalWrite(LED_BUILTIN, v ? HIGH : LOW);
  Serial.print("LED ");
  Serial.println(v ? "ON" : "OFF");
}

void onPeriodWritten(BLEDevice central, BLECharacteristic characteristic) {
  periodMs = constrain(periodChar.value(), 10, 1000);   // 10 ~ 1000 ms 로 제한
  periodChar.writeValue(periodMs);                      // 실제 적용된 값을 다시 써 둔다
  Serial.print("PERIOD ");
  Serial.println(periodMs);
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_BUILTIN, OUTPUT);
  pinMode(LEDB, OUTPUT);
  digitalWrite(LEDB, HIGH);

  if (!IMU.begin() || !BLE.begin()) {
    while (1) {                            // 시작 실패: 내장 LED 를 빠르게 깜빡인다
      digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
      delay(100);
    }
  }

  BLE.setLocalName(DEVICE_NAME);
  BLE.setDeviceName(DEVICE_NAME);
  BLE.setAdvertisedService(labService);

  labService.addCharacteristic(ledChar);
  labService.addCharacteristic(imuChar);
  labService.addCharacteristic(periodChar);
  BLE.addService(labService);

  ledChar.writeValue(0);
  periodChar.writeValue(periodMs);
  ImuPacket p0 = {};                       // 초깃값 (값이 비어 있으면 Read 가 오류를 낸다)
  imuChar.writeValue((const uint8_t*)&p0, sizeof(p0));

  BLE.setEventHandler(BLEConnected, onConnect);
  BLE.setEventHandler(BLEDisconnected, onDisconnect);
  ledChar.setEventHandler(BLEWritten, onLedWritten);
  periodChar.setEventHandler(BLEWritten, onPeriodWritten);

  BLE.advertise();
  Serial.print("READY ");
  Serial.print(DEVICE_NAME);
  Serial.print(" addr=");
  Serial.println(BLE.address());
}

void loop() {
  BLE.poll();

  // 끊김 이벤트를 놓쳐도(신호가 약해 연결이 시간 초과로 끊길 때 등) 2초마다 확인해 광고를 다시 켠다
  if (millis() - lastAdvCheck >= 2000) {
    lastAdvCheck = millis();
    if (!BLE.connected()) BLE.advertise();
  }

  // 새 값이 준비된 센서만 읽어 최신값을 갱신한다 (지자기는 갱신이 느리다)
  if (IMU.accelerationAvailable())  IMU.readAcceleration(ax, ay, az);
  if (IMU.gyroscopeAvailable())     IMU.readGyroscope(gx, gy, gz);
  if (IMU.magneticFieldAvailable()) IMU.readMagneticField(mx, my, mz);

  // central 이 Notify 를 구독(subscribe)했을 때만, 정해진 주기로 보낸다
  if (imuChar.subscribed() && millis() - lastSend >= periodMs) {
    lastSend += periodMs;                  // 정해진 간격으로 보낸다 (늦어진 시간이 누적되지 않는다)
    if (millis() - lastSend >= periodMs) lastSend = millis();   // 크게 밀렸으면 다시 맞춘다
    ImuPacket p;
    p.seq  = seq++;
    p.v[0] = toInt16(ax * 1000);  p.v[1] = toInt16(ay * 1000);  p.v[2] = toInt16(az * 1000);
    p.v[3] = toInt16(gx * 10);    p.v[4] = toInt16(gy * 10);    p.v[5] = toInt16(gz * 10);
    p.v[6] = toInt16(mx * 10);    p.v[7] = toInt16(my * 10);    p.v[8] = toInt16(mz * 10);
    imuChar.writeValue((const uint8_t*)&p, sizeof(p));   // 값 갱신 + Notify 전송
  }
}
