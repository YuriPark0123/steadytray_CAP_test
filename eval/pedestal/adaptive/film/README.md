# 돌발상황에 대응하는 G1

영상 생성 결과 `adaptive/results/monitor.mp4` · 1분 47초 · [모니터와 평가 조건](../FEEDBACK.md)

| 시작 | 장면 | 근거 |
|---|---|---|
| 00:03.20 | 추론 중 지름 80 mm 원통을 100 mm로 교체한다. 첫 요청은 취소하고 두 번째 응답은 형식 오류로 거절한다. 세 번째 계획으로 양손 배치 후 후진한다. | [추론과 동작](../results/online/cap.json) · [인계 검사](../results/online/monitor.json) |
| 00:50.64 | 엄지 회전 제한을 두 번 확인하고 한 손에서 양손으로 바꾼다. 왼쪽은 정상 동작 한 번을 두 번 재생하며 시계는 오른쪽 기준이다. | [정상](../results/open_check/cap.json) · [제한](../results/opposition/cap.json) |
| 01:12.80 | 원통에 아래로 3 N을 0.15초간 가한다. 왼쪽은 중단한 시점부터 화면을 고정했다. 오른쪽의 최종 오차는 손을 완전히 뺀 뒤 기록한 값이다. | [보정 끔](../results/feedback/grip/0-3/load.json) · [보정 켬](../results/feedback/grip/1-3/load.json) |
| 01:27.64 | 트레이에 옆으로 8 N을 0.2초간 가한다. 마지막 0.5초 동안 골반의 앞뒤 및 좌우 이동 폭 중 큰 값을 비교한다. | [보정 끔](../results/feedback/carry/0,8,4.5/transport.json) · [보정 켬](../results/feedback/carry/1,8,4.5/transport.json) |
| 01:41.04 | 파지 5조건과 운반 11조건을 보정 전후로 비교한다. | [32회 결과](../results/feedback/summary.json) |

네 장면은 별도 시험이다. 상단 시계는 영상 시간이며 아래 시계는 각 실험의 모의 시간이다. 물체 교체부터 취소 판정까지 걸린 0.36초도 모의 시간이다. 원본 실험에서 실제 모델을 호출했다. 영상은 저장한 자세를 MuJoCo에서 새 카메라와 조명으로 재생하고 구간별로 속도를 조절했다. 자막은 실행 기록을 요약했다. 배경음과 알림음은 합성했다. 접촉과 기울기 판정에는 시뮬레이터 내부값을 썼다.

## 다시 만들기

저장된 자료와 기존 시뮬레이션 환경, 시스템 Python의 NumPy와 Pillow, Noto Sans CJK와 DejaVu Sans Mono 글꼴, FFmpeg가 필요하다. 작업 폴더에는 빈 디렉터리를 사용한다. 렌더러는 같은 이름의 기존 프레임을 재사용한다. 아래 명령은 저장된 자세를 사용하며 결과 영상을 덮어쓴다.

```bash
p=eval/pedestal/adaptive/film
out=$(mktemp -d)
bash "$p/render.sh" "$out" 8
python3 -B "$p/compose.py" "$out"
ffmpeg -v error -xerror -i "$p/../results/monitor.mp4" -f null -
```

외력 시험 자세가 없으면 렌더링 전에 다음 두 명령으로 재생성한다. 기존 접촉 기록과 운반 CSV가 일치하는지 검사한다. 모델을 다시 호출하지 않는다.

```bash
bash eval/realtime/run.sh "$p/capture.py" 0
bash eval/realtime/run.sh "$p/capture.py" 1
```
