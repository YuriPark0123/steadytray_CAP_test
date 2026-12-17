# G1 전신 보행과 CaP → SteadyTray 인계

[복구 포함 영상 · 99.9초](recovery/SteadyTray_G1_1x.mp4) · [기본 영상 · 86.5초](walking/SteadyTray_G1_1x.mp4)

[![복구 실험 장면](recovery/poster.jpg)](recovery/SteadyTray_G1_1x.mp4)

Git LFS로 영상을 받은 후 [복구 실험](recovery/index.html)이나 [기본 실험](walking/index.html)의 HTML을 로컬 브라우저에서 열면 챕터별로 볼 수 있다.

## 복구 실험에서 확인할 구간

| 시작 | 동작 |
|---|---|
| 00:08 | 캔 태그가 시야에서 잘려 트레이를 기준으로 옆걸음 |
| 00:18 | 파지 전 작업 범위 검사에서 접근 보류. Astra에 복구 요청 |
| 00:25 | 책상 끝이 보이지 않아 전진을 금지하고 오른쪽으로 19.4 mm 이동한 뒤 재탐지 |
| 00:32 | 캔 옆으로 접근하고 접촉과 상승량 확인 |
| 00:42 | 캔을 들고 왼발과 오른발 각각 세 걸음 이동 |
| 01:06 | 다음 정책의 인수 조건과 관측을 Astra에 전달 |
| 01:13 | 정렬 보정, 양손 파지, 정지 검증 |
| 01:30 | 전신 정책으로 전환하고 트레이를 들어 후진 |

[보행 제어기](gait.py)는 골반 고정을 해제하고 지면 접촉과 관절 토크로 균형을 잡는다. 기존 고정 베이스 실행기는 비교용으로 유지했다. [실시간 실행기](capture.py)는 MuJoCo를 2 ms 간격으로 진행하고 RGB-D 및 AprilTag 검출을 30 Hz, 운반 정책을 50 Hz로 실행한다. 카메라 전달 시간에는 30 ms 하한을 뒀다. 외부 장면은 기록한 관절 궤적을 경과 시각에 맞춰 렌더링했다.

[정책 목록](../../cap_pnp/policy_catalog.json)에서 SteadyTray가 요구하는 진입 조건을 정의한다. Astra가 관측에 따라 CaP의 준비 동작을 제안하고 [인계 검사](../../cap_pnp/bridge_contract.py)가 각 동작의 효과와 전환 직전 상태를 확인한다. 보행 중 손가락 접촉이 부족한 상태가 세 표본 연속 이어지면 중단한다. 정지 후에는 양발 지지와 골반 속도를 200 ms 동안 확인한다. 파지 전 범위 이탈에 대한 복구 요청은 옆걸음 또는 접근 후 재관측과 중단 중에서만 선택할 수 있다.

| 실행 기록 | 실제 경과 | 물리 시간 | 후진 | 운반 중 캔 최대 기울기 | 최종 방향 |
|---|---:|---:|---:|---:|---:|
| [복구](recovery/report.json) · [발 궤적](recovery/walk_audit.json) · [지연](recovery/timing.json) | 99.901초 | 99.900초 | 0.921 m | 4.78° | −19.6° |
| [기본](walking/report.json) · [발 궤적](walking/walk_audit.json) · [지연](walking/timing.json) | 86.525초 | 86.524초 | 1.106 m | 7.42° | −18.5° |

[저장 계획 회귀 시험](regression)은 6개 조건에서 운반을 완료했다. 최종 방향 오차는 성공 조건에서 제외했다. 전신 보행은 MuJoCo 전용이며 실기 보행기와의 일치 여부, 통신 지연, 실물 제어기 전환을 검증하지 않았다. 위험시 실행 중단은 시뮬레이션 종료를 뜻한다.

## 재현

저장소 루트에서 실행한다. [CaP 환경](../../cap_pnp/README.md)의 Python 3.11, MuJoCo 3.2.6, PyTorch, NumPy, SciPy, OpenCV, apriltag와 Unitree SDK2 Python 및 Cyclone DDS가 필요하다. SDK는 명령 직렬화와 CRC 검사에만 쓴다. 영상 제작에는 Pillow, imageio, imageio-ffmpeg와 Ubuntu의 Noto CJK 및 DejaVu 폰트가 필요하다. 실행기는 환경의 python 또는 CAP_SIM_PYTHON을 사용한다.

```bash
git lfs pull
bash eval/realtime/run.sh eval/realtime/test_gait.py
bash eval/realtime/run.sh -m unittest test_bridge_contract test_policy_orchestrator test_grasp_monitor test_grasp_feedback
bash eval/realtime/run.sh eval/realtime/trial.py --start-side -.06 --seed 1
bash eval/realtime/run.sh eval/realtime/audit_walk.py recovery
```

trial.py는 저장된 계획으로 실행하며 모델 호출이 없다. 실시간 실험은 EGL GPU와 Astra 모델을 사용할 수 있는 로그인된 Codex가 필요하다. codex가 PATH에 없으면 CAP_CODEX_BIN을 지정한다. 아래 명령은 새 폴더에 기록한다. 기본 장면은 --seed 1을 생략한다. 영상 구성 스크립트는 제공한 두 실험처럼 시야 회복, 파지, 인계 보정, 운반을 완료한 기록에 맞췄다.

```bash
bash eval/realtime/run.sh eval/realtime/capture.py new_walk --start-side -.06 --seed 1
for task in audit_walk check render compose package; do
    bash eval/realtime/run.sh "eval/realtime/$task.py" new_walk || break
done
```

원본 카메라 프레임과 렌더링 중간 파일은 새로 실행할 때 생성된다. 저장된 states.npz와 report.json으로 발 높이와 지연을 다시 계산할 수 있다.
