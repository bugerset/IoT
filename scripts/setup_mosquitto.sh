#!/bin/bash
# 젯슨에 비밀번호 있는 mosquitto 브로커를 세운다.  실행 (저장소 맨 위 폴더): sudo bash scripts/setup_mosquitto.sh
# 공개 브로커는 아무나 접속하니 폰의 "경보 꺼줘"를 막아 둔다(agent/mqtt_link.py trusted).
# 비밀번호가 있는 로컬 브로커면 보호자 폰에서 경보 해제까지 되고, 외부인은 알림을 못 본다.
# guardian 비밀번호는 무작위로 만들어 ~/.mqtt_guardian (본인만 읽기) 에 둔다. 화면에 찍지 않는다.
set -euo pipefail
U=${SUDO_USER:?sudo 로 실행하세요}
H=$(getent passwd "$U" | cut -d: -f6)
PWKEEP="$H/.mqtt_guardian"

apt-get install -y mosquitto mosquitto-clients

# 비밀번호: 이미 있으면 그대로 다시 쓴다 (스크립트를 두 번 돌려도 폰 설정이 안 깨지게)
if [ ! -s "$PWKEEP" ]; then
  openssl rand -base64 24 | tr -d '/+=\n' | cut -c1-20 > "$PWKEEP"
fi
chown "$U:$U" "$PWKEEP"; chmod 600 "$PWKEEP"
PW=$(cat "$PWKEEP")

mosquitto_passwd -c -b /etc/mosquitto/passwd guardian "$PW"
chown mosquitto: /etc/mosquitto/passwd; chmod 600 /etc/mosquitto/passwd
printf "listener 1883\nallow_anonymous false\npassword_file /etc/mosquitto/passwd\n" > /etc/mosquitto/conf.d/fallcare.conf
systemctl enable mosquitto >/dev/null 2>&1
systemctl restart mosquitto
sleep 1
echo "서비스: $(systemctl is-active mosquitto)"

# 시험 1: 비밀번호로 보내고 받기
OUT=$(mktemp)
mosquitto_sub -h localhost -u guardian -P "$PW" -t aiot-hs/test -C 1 -W 5 > "$OUT" 2>&1 &
sleep 1
mosquitto_pub -h localhost -u guardian -P "$PW" -t aiot-hs/test -m hello
wait || true
if grep -q hello "$OUT"; then echo "인증 접속: OK"; else echo "인증 접속: 실패"; fi
rm -f "$OUT"

# 시험 2: 비밀번호 없이는 막혀야 한다
if mosquitto_pub -h localhost -t aiot-hs/test -m x >/dev/null 2>&1; then
  echo "익명 접속: 경고 - 열려 있음"
else
  echo "익명 접속: 거부됨 OK"
fi
echo "젯슨 IP: $(hostname -I)"
echo "폰 앱 비밀번호 보기: cat ~/.mqtt_guardian"
