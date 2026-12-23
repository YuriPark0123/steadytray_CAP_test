# G1 + Revo2: Code-as-Policy pick and place (MuJoCo 검증) — 2026-12-16

[현재 실험 · 물체 교체, 양손 파지 전환, SteadyTray 인계와 운반](../eval/pedestal/README.md)

과제: 책상 앞에 선 G1이 **오른손 BrainCo Revo2 Touch**로 책상 위 캔(뚜껑에 AprilTag)을 **옆에서 잡아**(위에서 잡기 금지)
책상 위 트레이에 세워 놓는다. 기존 단일 팔 실험은 아래에 설명한다.

## 캔 놓기부터 양손 운반까지 한 장면에서 실행

저장소 루트에서 `g1_deploy` 환경을 사용한다. 기본 정책은 `exported/policy_9999.pt`다.

```bash
export MUJOCO_GL=egl
python cap_pnp/test_carry.py
python cap_pnp/run_chain.py --video chain.mp4 --out results/chain.json
python cap_pnp/run_chain.py --program cap_pnp/programs/carry_right.py --out results/right.json
python cap_pnp/sweep_chain.py --episodes 12 --seed 0 --workers 4 --out results/sweep
```

- `run_chain.py`의 기본 프로그램은 캔을 쟁반 중앙 부근에 놓고 양손으로 잡아 후진, 좌회전, 전진, 정지를 수행한다. `carry_right.py`는 정중앙에 놓고 오른쪽으로 돌아 짧게 걷는다. 둘 다 오프라인 예제다.
- 지시문을 생략하면 `--backend file`로 저장된 코드를 재생한다. 외부 모델을 쓰려면 `ANTHROPIC_API_KEY`와 `CAP_MODEL`을 설정하고 `--backend anthropic --instruction "…"`을 쓴다. 외부 API에 프롬프트와 지시문을 전송하며 생성물은 `cap_pnp/programs/generated/`에 기록된다. AST 검사는 완전한 실행 격리를 제공하지 않는다.
- `--seed N`으로 한 조건을 재현한다. 시작 위치는 뒤로 0~4 cm, 좌우 ±2 cm, 쟁반은 앞뒤 ±5 mm, 좌우 ±2 cm, yaw ±3°, 책상은 725~735 mm다. 캔 반지름은 30~34 mm, 높이는 110~130 mm, 질량은 120~200 g이다. 캔과 쟁반 치수는 주어진 값이다.
- `--policy 경로`로 다른 TorchScript 정책을 시험한다. 기본 `--elbow-bias 0.14`는 기존 정책에서 하중에 따른 팔 처짐을 보정한다. 새 정책에서는 `--elbow-bias 0`도 비교한다.
- 운반 목표(`carried`)의 `success`는 프로그램 정상 종료, 들기 2 cm 이상, 운반 중 골반 최대 변위 20 cm 초과 및 50 Hz 안정성 검사를 요구한다. 양 기둥 접촉 유지, 골반 높이 55 cm 초과, 쟁반 기울기 25° 미만, 캔 기울기 30° 미만, 캔 중심이 평평한 면 안쪽이고 바닥 높이 오차가 15 mm 미만인지 확인한다. 명령 경로를 정밀 추종했는지는 따로 평가해야 한다. 정상 통과 시 종료 코드 0이다.
- `tray_vision`은 검출된 쟁반 포즈와 시뮬레이터 기준값의 최대 절대 오차다. `desk_contacts`는 50 Hz에서 관찰한 로봇과 책상의 접촉 링크다. `timeline`은 정책 전환부터 2 Hz로 저장하고 `carry`는 들어 올린 뒤 보행 구간만 집계한다.

### 한국어·영어 지시로 CaP와 SteadyTray 선택하기

RoboBRIDGE-X의 정책 설명과 실행 조건 검사 방식을 이 장면에 적용했다. 별도 서버나 RoboBRIDGE-X 설치는 필요 없다. [정책 목록](policy_catalog.json)에 두 정책의 역할, 관측, 명령과 실행 전후 상태를 정의한다. [오케스트레이터 지침](prompts/orchestrator.md)과 이 목록을 Astra에 함께 전달한다.

| 정책 | 담당 작업 | 완료 조건 |
| --- | --- | --- |
| `cap` | 캔 집기와 보정, 놓기, 정렬, `grasp_handles()` | 골반 지지를 유지하고 양쪽 손잡이에 각각 2개 이상 링크가 3회 연속 접촉 |
| `steadytray` | `lift_tray()`, 후진, 회전, 전진, 정지 | 들어 올리는 순간부터 SteadyTray를 실행한다. 운반 중 캔, 손잡이 접촉, 균형을 50 Hz로 검사한다. |

#### SteadyTray 인수 조건에 맞춰 CaP의 종료 상태 만들기

[전환 계약](policy_catalog.json)의 `steadytray.entry_contract`가 목표 상태를 정한다. Astra는 이 조건을 만족시키는 동작을 `cap.effects`에서 골라 선행조건 순으로 배치한다. 기존에 저장한 명령 목록은 그대로 재생할 수 있다. 새 계획의 `ensure`는 조건이 이미 충족되면 동작을 건너뛴다. [실행기](bridge_contract.py)는 동작 뒤에 새로 관측해 효과를 확인한다.

```bash
python cap_pnp/run_chain.py --handoff contract --instruction "캔을 트레이에 올리고 손잡이를 잡아 들어 캔을 넘어뜨리지 않고 이동해라" --out results/contract.json
```

- **기본 `preplanned`** 모드에서 Astra는 처음에 조건별 대응을 작성한다. 로컬에서 조건에 따라 동작을 선택하고 확인한다. 추가 추론 대기가 없다.
- **`contract`** 모드에서는 캔을 놓고 양손이 비어 있을 때 Astra가 수신 정책의 계약, 현재 측정값, 가능한 CaP 동작을 받아 부족한 부분을 다시 작성한다. 예를 들어 정렬됐으면 파지와 정지만 요청한다. 위치가 틀어졌으면 후속 파지 전에 상대 이동을 추가할 수 있다. 보정값은 로봇 기준 mm이고 앞과 왼쪽이 양수다. 시뮬레이션에서 한 번의 보정 거리는 100 mm 이하로 제한한다. 기존 다단계 정렬도 선택할 수 있다.
- 추론 중 물리는 계속 진행한다. 양손 접촉, 지지, 책상 접촉과 캔 안착 상태를 약 10 ms마다 감시한다. 응답 직후 다시 읽은 위치에 적용해도 허용 오차 안에 들어오는 보정만 실행한다. 실패한 동작을 그대로 반복하지 않는다. 인식 누락, 충족되지 않은 선행조건, 보정 실패 또는 전환 직전 상태 이탈 시 중단한다.
- `results/contract.json`의 `program.orchestration.decisions`에서 Astra가 받은 관측과 출력 코드를 확인한다. `program.orchestration.bridge.events`는 이전 상태, 수행하거나 생략한 동작, 각 동작 직후의 오차, 전환 직전 검사를 남긴다. `accepted`가 있어야 전환한다. 모델이 기준을 바꾸거나 관절에 직접 명령할 수 없다.
- 정렬 오차는 각 축 15 mm 미만, 회전은 5° 이내다. 캔 중심은 트레이 중심에서 75 mm 이내에 있고, 기울기는 캔 10° 미만, 트레이 5° 미만이어야 한다. 양쪽 손잡이마다 두 개 이상 링크의 지속 접촉을 확인하고 200 ms 동안 20 ms마다 관절 속도가 0.15 rad/s 이내인지 확인한다. 골반 지지를 해제한 뒤 기존 2초 팔 전환을 사용한다. 이 수치는 MuJoCo 시험 조건이다.
- 이 경로는 MuJoCo 전용이다. `--handoff live`는 파지 후 다음 정책을 재선택하는 기존 비교 모드다. 포즈를 바꾸는 준비 요청은 `contract`에서 파지 전에 처리한다. `--backend plan` 재생은 저장된 초기 조건 프로그램을 사용하며 두 번째 모델 응답을 재사용하지 않는다.

#### 정책 선택과 실행

1. 모델은 목표와 `use_policy(...)`가 포함된 실행 계획을 생성한다. [실행기](policy_orchestrator.py)는 움직이기 전에 모든 명령의 소속 정책, 순서, 인수와 최종 상태를 검사한다. 놓기(`placed`)나 손잡이 잡기(`handles`)에서 끝나는 지시는 CaP만으로 완료한다. 들기(`lifted`)나 운반(`carried`)에는 정책 전환이 필요하다.
2. 기본값 `--handoff preplanned`에서는 Astra가 처음에 두 정책의 순서와 동작을 모두 선택한다. 실행기는 SteadyTray가 필요하면 CaP를 시작하기 전에 가중치를 읽고 별도 이력으로 다섯 번 예열한다. 전환 직전과 들기 직전에 양손 접촉 수와 파지 확인 여부, 캔 안착, 캔과 쟁반 기울기, 책상 접촉, 골반 지지 및 현재 제어기를 로컬에서 검사한다. 조건이 맞지 않으면 중단한다. 이 구간에서는 모델 서버 응답을 기다리지 않는다.
   - `--handoff live`는 손잡이를 잡은 뒤 원문과 관측 요약, 남은 명령을 Astra에 다시 보낸다. 응답 대기 중에도 물리와 파지 검사를 계속한다. 모델이 고른 정책이 초기 계획과 일치해야 재검사로 넘어간다. 거절이나 호출 실패 시 중단한다.
3. 이동 경로를 생략하면 책상에서 약 0.9 m 물러나 정지한다. 위치와 경로를 명시하려면 아래 예제를 참고한다. `program.orchestration.stages`에 초기 계획, `decisions`에 전환 시점 관측과 선택 출처(`source`), 추가 호출 여부(`model_call`), `trace`에 `select_policy`, `grasp_handles`, `policy_handoff`, `lift_tray`, `policy_complete`가 기록된다.

`--instruction`을 주면 기본적으로 `gpt-6.3-astra`가 프로그램을 생성한다. [Codex App Server v2](https://developers.openai.com/codex/app-server/)와 현재 Codex의 ChatGPT 로그인을 사용하므로 네트워크 연결이 필요하고 계정 사용량에 반영된다. 프롬프트와 지시문을 전송한다. `--handoff live`에서는 전환 시 위에 나열한 관측 요약과 남은 명령도 전송한다. 영상은 전송하지 않는다. 별도 API 키나 인증 파일을 코드에 넣지 않는다. 임시 디렉터리에서 읽기 전용 세션으로 실행하고 계정 유형과 모델 목록을 확인한다. 실패하면 다른 모델로 자동 전환하지 않는다.

`codex login status`로 인증을 확인한다. PATH에 있는 클라이언트에서 모델이 보이지 않으면 `CAP_CODEX_BIN`에 최신 Codex 실행 파일을 지정한다. 시험 환경은 VS Code에 포함된 Codex 0.178.0-alpha.5다. `--model`로 계정에 표시되는 다른 Astra 모델을 선택할 수 있다.

오프라인 실행은 `--backend local`을 명시한다. 이 경우 PyTorch와 Transformers(시험 버전 2.10, 4.57.6)가 필요하다. `Qwen/Qwen3-1.7B`를 Hugging Face 캐시에 준비하거나 `--model`에 로컬 모델 폴더를 지정한다. 실행 중 모델을 다운로드하지 않는다.

```bash
export MUJOCO_GL=egl
# 필요시 export CAP_CODEX_BIN=/path/to/codex
# 오프라인 모델은 CAP_LLM_PYTHON에 별도 Python 실행 파일을 지정할 수 있다.
python cap_pnp/run_chain.py --instruction '캔을 잡아서, 트레이에 올려놓고, 트레이 손잡이를 잡아서 들어올리고, 캔을 넘어뜨리지 않고 이동해라.' --out results/transport.json
python cap_pnp/run_chain.py --instruction 'Place the can on the tray and stop there.' --out results/placed.json
python cap_pnp/run_chain.py --instruction '캔을 쟁반 오른쪽에 올려놓고 쟁반을 들어 좌회전 135도 한 다음 1.2미터 걸어가.' --generate-only --out results/preview.json
PLAN=$(python -c 'import json; print(json.load(open("results/preview.json"))["program"]["saved"])')
python cap_pnp/run_chain.py --backend plan --program "$PLAN" --out results/replay.json
python cap_pnp/test_language.py
python cap_pnp/test_policy_orchestrator.py
python cap_pnp/test_field.py
python cap_pnp/test_flow.py
python cap_pnp/test_timing.py
python cap_pnp/test_grasp_monitor.py
python cap_pnp/test_grasp_feedback.py
```

- 운반 시 모델은 쟁반 위 위치(중앙 또는 앞 3 cm, 좌우 3 cm), 그 이후 회전과 전진 순서 및 인수를 정한다. 각도를 생략한 좌우 회전은 90°로 요청한다. 회전 10~180°, 전진 0.25~5 m, 최대 8회 후 정지한다. 전방에 책상이 있어 경로에 따라 실패할 수 있다.
- `astra`, `local`, `plan`은 전체 코드를 파싱한 뒤 등록된 함수에 리터럴 인수만 전달한다. 모델 코드를 Python으로 직접 실행하지 않는다. 생성 실패 시 기본 프로그램으로 대체하지 않는다. 문법 검사를 통과해도 사용자 의도를 오해할 수 있다. `--generate-only`로 먼저 확인할 수 있다.
- JSON의 `program`에 원문, 모델, 클라이언트 버전 또는 모델 리비전, 코드, 해시와 생성 시간을 기록한다. 생성 코드는 결과 파일 옆 `generated/`에 저장한다. `trace`에 캔 위치, 회전 구간의 상대각, 전진 시작 방향에 투영한 골반 변위와 마지막 전진 후 정지 거리(`stopped_distance`)를 기록한다. 배치 오차 2 cm, 회전 구간 오차 10°, 전진 오차 15 cm 초과나 로봇과 책상의 접촉 시 실패한다. 10 Hz로 시뮬레이터 골반 자세를 읽어 보정한다. 정지 중에도 자세가 변하고 횡방향 오차는 따로 제한하지 않는다.
- 시뮬레이션 전용이다. Astra는 기본적으로 초기 계획에 한 번 호출한다. `--generate-only`는 초기 계획까지만 생성한다. `--backend plan`은 모델 호출 없이 저장된 선택을 재생하고 전환 조건은 그대로 검사한다. 이전 형식도 읽을 수 있다. `--backend local`은 기존 고정 순서 운반 프로그램을 생성한다. 관절 제어와 동작 중 피드백 처리는 기존 IK와 SteadyTray 정책이 맡는다.

### 시야 밖의 캔과 거리가 먼 캔에 접근하기

`pick_can()`은 빈손일 때 캔을 다시 찾고, 필요하면 `walk(dx, dy)`로 이동한다. 캔이 안 보이면 먼저 제자리에서 다시 보고, 트레이 태그나 깊이에서 찾은 두 손잡이로 좌우 오차를 추정한다. 전방에 먼 책상만 보이면 모서리까지 거리를 확인하고 짧게 전진할 수 있다. 탐색은 전진과 횡이동을 합쳐 최대 네 번이다. 이동 후 두 프레임에서 새 캔 위치가 1 cm 이내로 일치해야 한다. 트레이와 손잡이는 탐색에만 사용하며 캔 좌표를 대신하지 않는다.

- 접근은 한 번에 최대 12 cm, 기본 다섯 번까지다. 이동 후 캔을 재검출하고 전진 전에는 깊이로 책상 앞 모서리를 확인한다. 책상과 골반 사이에 최소 20 cm를 남긴다. 목표는 전방 42 cm, 오른쪽 22 cm 부근이며 팔의 도달 가능성도 확인한다. 단서가 부족하거나 접촉 이상이 있으면 중단한다.
- MuJoCo의 CaP는 골반이 고정돼 있어 책상과 물체, 충돌 경계를 함께 이동해 상대 변위를 재현한다. 손잡이 높이와 배치는 이 장면을 기준으로 한다. 실제 다리 보행은 SteadyTray로 전환한 뒤 시뮬레이션한다. 실기용 자율 접근은 검증하지 않았다.
- `--start_back`은 뒤로, `--start_side`는 오른쪽으로 떨어진 거리(m)다. 아래 예제는 뒤로 24 cm, 왼쪽으로 18 cm에서 시작한다. 초기 전방 거리를 1 m로 설정하려면 두 옵션을 `--start_back 0.60`으로 교체한다.

```bash
python cap_pnp/run_chain.py --instruction 'Pick up the can, put it on the tray and carry the tray.' --start_back .24 --start_side -.18 --handoff live --video results/approach.mp4 --states results/poses.npz --out results/approach.json
```

### 단일 팔 실기 전 읽기 전용 점검

로봇 PC의 저장소 루트에서 카메라와 관절 상태를 읽는다. 아래 도구는 손, 팔, 다리에 명령을 보내지 않는다. 자동 검색이 안 되면 실제 네트워크 인터페이스를 `--net`으로 지정한다. `--no-dds`는 고정 기립 모델로 카메라 입력만 점검한다. 이 모드로 실제 관절 자세에 따른 위치 오차를 검증할 수 없다.

```bash
python cap_pnp/tools/cap_perception_check.py --n 100 --timing-out results/preflight.json
```

- 캔과 트레이를 움직이지 않은 상태에서 `can_seen`, `tray_seen`, `can_sized`, `tray_measured`와 `max_can_miss_frames`를 확인한다. 태그를 읽어도 깊이로 크기를 측정하지 못할 수 있다.
- 줄자로 측정한 캔 중심을 미터로 `--reference-can X Y Z`에 주면 `can.bias_xyz_mm`에 관측 중앙값에서 실측값을 뺀 차이가 기록된다. 골반 기준 앞이 +X, 왼쪽이 +Y, 바닥 기준 위가 +Z다. `p95_spread_mm`은 중앙값 주변의 흔들림이다. 절대 위치 정확도는 별도로 확인해야 한다.
- `support_tilt_deg`는 캔 주변 지지면의 추정 기울기다. 수평인 책상에서 값이 크면 카메라 장착각과 관절 상태를 먼저 확인한다. 기본 설정은 보정하지 않는다. 장착각 오차를 ±1.5°로 모의한 시험에서 실패가 있었다.
- `timing.tag_compute`, `size_compute`, `tray_compute`는 계산 시간이다. `unknown_clock_frames`가 있으면 해당 프레임의 `receipt_to_*`는 수신 이후 시간만 나타낸다. 점검 도구는 캔과 트레이를 모두 처리하므로 연속 프레임 검사 간격은 카메라의 프레임 주기와 다를 수 있다.
- `run_real.py`는 단일 팔 실험용이다. 기본 파일 프로그램은 손을 준비하고 캔을 다시 확인한 뒤에 팔을 뻗는다. 위치 차이가 3~25 mm면 같은 방향에서 다시 계획한다. 그보다 크거나 확인에 실패하면 중단한다. 팔로 태그가 가려지는 동안의 물체 이동은 추적하지 않는다. 놓기 전에 파지를 재검사하고 첫 하강량을 5 mm로 줄였다. 안착 검사에는 반지름도 포함한다. 이 변경은 MuJoCo에서만 시험했다.
- 실기 카메라는 관절 상태를 반영해 매번 포즈를 갱신한다. 수신 때 호스트 기준 150 ms를 넘긴 영상을 최대 세 프레임까지 다시 확인하고 관절 상태가 100 ms를 넘겼으면 카메라 사용을 중단한다. 이 값은 실험 설정이다. 장치 시계만 제공되는 경우 영상의 절대 나이를 판정할 수 없다. 첫 관측은 준비용으로 버린다. 단일 팔 프로그램은 미검출 시 제자리에서 재확인하고, 계속 보이지 않으면 멈춘다. 실기 탐색 보행은 별도 옵션으로만 켠다.
- `--dry-run`은 모터 명령을 보내지 않는다. 손 접촉도 발생하지 않으므로 파지 성공 시험에 사용할 수 없다. 하단 실기 전 확인 항목을 참고한다.

### 단일 팔 집기와 양손 전환 점검

**실물 검증 전이다.** 아래 명령은 저장소 루트에서 실행한다. `--plan-only`는 로봇을 열지 않는다. Astra는 기존 로그인과 모델 연결이 필요하다. `--backend plan --program 파일.py --plan-only`로 저장한 계획도 확인할 수 있다.

```bash
python cap_pnp/run_real.py --backend astra --plan-only --instruction "캔을 집어서 트레이에 올려놔."
python cap_pnp/tools/cap_perception_check.py --net eth0 --n 100 --timing-out results/camera.json
python cap_pnp/run_post_check.py --out results/post_sim.json
python cap_pnp/run_post_check.py --iface eth0 --n 30 --out results/post_readonly.json
```

- `run_real.py`는 작은 평면 트레이용이다. Astra와 저장 계획은 모든 단계를 검증한 뒤 `placed`와 `center` 조합만 로컬 집기 프로그램에 연결한다. 실제 놓는 지점은 도달 가능한 트레이 안쪽이다. 중심점까지의 정밀 배치는 보장하지 않는다. 운반 지시는 실행 전에 거절한다. 기존 `file`과 `anthropic`은 별도 프로그램 실행 경로다.
- 기본 프로그램은 엄지 대립과 굽힘을 0으로 펴고 접근한다. 접근 중 엄지 접촉 시 현재 구간 시작점으로 물러난다. 접촉이 사라졌을 때만 다시 인식해 한 번 더 시도한다. 마지막 진입에서 걸렸으면 손목 쪽으로 목표를 10 mm 옮기고 역기구학을 다시 확인한다. 목표 위치에서 엄지를 대립시킨 뒤 손을 닫는다.
- `--touch-threshold`는 Revo2 원시 접촉 기준이다. 기본 50은 실물 보정 전 값이다. 엄지와 다른 두 손가락 이상이 3회 연속 닿아야 든다. 덜 닿은 손가락만 최대 4번 조정한다. 든 뒤에는 태그로 상승량과 손 안의 위치를 확인한다. 안 보이면 접촉을 유지하면서 왼쪽으로 최대 55 mm씩 두 번 옮겨 확인한다. 계속 안 보이면 놓기를 중단한다. 물체가 손에 남을 수 있다.
- `--level-desk`는 수평을 확인한 책상과 높이 120 mm의 캔에서만 사용한다. 카메라 점검과 단일 팔 제어가 같은 평면 추정 함수를 사용한다. 세 추정치 중 하나라도 ±2°를 넘거나 범위가 0.25°보다 크면 중단한다. 점검 결과는 다른 실행에 자동 적용되지 않는다.
- 보행은 기본 꺼짐이다. `--allow-walk`는 한 번에 최대 12 cm의 접근을 허용한다. `--search-walk`도 켜면 빈손일 때 제자리 재관측 후 트레이와 책상 모서리를 두 번 확인하고 최대 세 번 8 cm 이내로 탐색한다. 캔 위치가 두 프레임에서 1 cm 이내로 일치해야 계속한다. 경로상의 사람이나 장애물을 감지하는 기능은 없다.
- `run_post_check.py`는 기둥 손잡이 트레이에 캔을 놓은 상태로 시작한다. 기본은 MuJoCo다. `--iface` 사용 시 G1 상태와 D435를 읽고 정책 출력을 계산한다. 전신·팔 명령을 송신하지 않는다. 영상 시각이 불명확하거나 75 ms 초과, 관절 상태가 100 ms 초과, 태그 누락 시 중단한다. `outside_model_limits`와 `outside_ik_limits`는 각각 모델의 관절 한계와 팔 제어에서 좁혀 둔 범위를 뜻한다. 이 도구는 정지 자세의 진단용이다.
- **`--grip-test`를 추가하면 손가락이 실제로 움직인다.** 트레이를 완전히 받치고 양손을 미리 대기 자세에 정렬해야 한다. 두 손목 오차가 각각 10 mm와 5° 이내인지 검사한다. 양손의 서로 다른 `--left-port`, `--right-port`와 `--left-id`, `--right-id`, 보정한 `--touch-threshold` 및 `GRIP` 입력이 필요하다. 양손 각각 엄지와 다른 손가락 하나 이상을 세 번 검사하고 대기 자세 복귀를 시도한다. 팔 자동 정렬, 트레이 들기, 실물 제어기 전환은 포함하지 않는다.

### 추론 지연과 관측 시점 확인

- Astra와 local 모델로 지시를 실행할 때 추론은 별도 스레드에서 진행한다. 메인 스레드는 대기 중 실제 경과 시간에 맞춰 2 ms 단위로 물리를 진행한다. `--handoff live`에서는 약 10 ms마다 양손 접촉과 안착 조건을 검사하고 한 번이라도 실패하면 전환을 거부한다. `trace`의 `inference_clock`에 대기 시간, 시뮬레이션 시간, 스텝 수와 검사 결과를 남긴다. 나머지 구간은 가능한 속도로 계산한다.
- `--video`는 20 Hz로 자세와 책상 위치를 모아 실행 후 렌더링한다. `--states`는 같은 궤적을 NPZ로 저장한다. `--generate-only`는 시뮬레이터를 시작하지 않는다.

- `run_chain.py` 결과의 `timing`은 이 PC의 실제 경과 시간이다. `load_ms`는 모델과 모듈 로딩, `warmup_ms`는 사전 예열, `inference`는 운반 중 시뮬레이터 관측 구성부터 정책 출력까지의 시간이다. `over_period`는 이 계산만으로 설정된 제어 주기를 넘긴 횟수다. 카메라 전송과 하드웨어 통신은 포함하지 않는다. `check_ms`는 첫 전환 조건 검사만 측정한다. 전환이 필요 없는 CaP 단독 계획은 예열하지 않는다.
- 아래 카메라 점검은 모터 명령을 보내지 않는다. 로봇 PC에서 실행한다. `--no-dds`는 관절 상태를 구독하지 않고 모델의 기립 자세를 사용하므로 위치 교정에 쓰지 않는다. `--timing-out`은 표시용 0.2초 대기를 생략한다.

```bash
python cap_pnp/tools/cap_perception_check.py --no-dds --n 300 --timing-out results/camera_timing.json
```

- 실기 단일 팔 프로그램 `run_real.py`의 선택 옵션 `--timing`은 기존 센서 읽기와 명령만 계측한다. `--dry-run`은 카메라가 필요하며 손과 팔 통신은 측정하지 않는다. 실제 통신이 있으면 `arm_publish_interval`은 팔 명령 송신 간격, `hand_step`은 대기를 포함한 손가락 명령 한 단계, `hand_write`와 `touch_read`는 개별 통신 시간이다. `finger_read`는 추가 읽기를 수행하는 `--monitor-grasp`를 함께 쓸 때만 기록한다.
- `frame_to_can_pose`는 RGB와 깊이 프레임 중 더 오래된 호스트 시각부터 캔 위치를 계산하기까지의 시간이다. `frame_to_pre_grasp`와 `frame_to_wrap`은 마지막으로 검출한 캔 관측에서 각 손동작을 지시하기까지의 시간이다. 시계가 일치하지 않거나 시각이 없으면 `receipt_to_*`로 따로 기록한다. 이 값은 프로그램이 프레임을 받은 뒤부터 잰 하한이다. 미검출 시 이전 관측은 계측에서 제외한다.
- 모든 통계는 ms 단위로 표본 수, 중앙값, 95·99백분위수, 최댓값을 기록한다. 계측은 진단용이며 지연에 따라 실기 동작을 바꾸지 않는다. 카메라 점검 도구는 관절 측정 후 `mj_camlight`로 카메라 위치도 갱신한다. 실기 제어에 적용하기 전에 실제 장착 변환과 추정 좌표를 검증해야 한다.

### Revo2 파지 확인

[AgenticTactileVLA](vendor/agentic_tactile_vla/README.md)의 MIT 코드 중 접촉 추정과 판정 부분을 사용한다. 저자가 G1 + Revo2에서 실물 실험을 보고했으나 공개된 구현은 재작성 후 실물에서 재검증하지 않았다. 별도 GR00T 정책이나 손가락 자동 보정은 사용하지 않는다.

운반 시뮬레이션의 `pick_can()`에 피드백을 적용했다. Astra와 로컬 언어 실행, 계획 재생 및 두 운반 예제가 공유한다. 모델이 손가락 각도를 지정하지 않는다.

1. 캔을 쥐는 동안 손가락 목표와 실제 위치를 50 Hz로 비교한다. 세 손가락 이상의 지지 판정과 함께 80 ms에 걸쳐 세 번 연속 닿은 엄지와 나머지 두 손가락 이상에서 굽힘 목표 대비 0.02 rad 이상의 차이를 확인한다. 시뮬레이션의 촉각은 손과 외부 물체의 접촉을 나타내며 물체의 종류를 구분하지 않는다.
2. 일부만 닿았다면 최대 4회에 걸쳐 닿지 않은 손가락을 회당 최대 0.07 rad 더 닫는다. 보정 중 처음 닿은 손가락에는 최대 0.04 rad를 한 번 더 준다. 처음부터 닿은 손가락은 접촉 유지 중 그대로 둔다. 관절 상한과 기본 쥐기 각도 + 0.12 rad 중 작은 값까지 허용한다.
3. 접촉이 없거나 보정이 실패하면 엄지부터 풀고 손을 물린다. 카메라로 재측정해 한 번만 재시도한다. 들어 올린 후 접촉이 끊기거나 보이는 캔이 5 cm 이상 따라 올라오지 않으면 중단한다. 들어 올린 순간 태그가 가려지면 연속 접촉으로 판정한 뒤 쟁반 위에서 재측정한다. 공중에서 다시 잡지 않는다.
4. 손잡이는 양쪽 각각 세 번 연속으로 2개 이상의 링크가 닿아야 한다. 한 링크만 닿은 쪽은 엄지를 0.04 rad씩 최대 세 번 조정한다. 접촉이 없는 쪽이 있으면 보행 정책을 시작하지 않는다.

결과 JSON의 `trace`에서 `grasp_support`, `adjust_grasp`, `retry_grasp`, `verify_lift`, `handle_support`, `adjust_handle`을 확인한다. 자동 보정은 MuJoCo 운반 경로에서만 동작한다.

- 단일 팔 실기 프로그램 `run_real.py`에서 선택 옵션 `--monitor-grasp`은 위치 판정을 기록한다. 기본 집기 경로에서는 접촉한 손가락의 명령과 측정 위치 차이가 0.02 rad 이상일 때만 지지로 인정한다. 이 옵션은 추가 직렬 읽기로 지연이 생긴다. 기본값은 꺼져 있다. 실물 검증 전이며 dry-run에서는 측정값이 없어 판정이 비어 있다.
- [원본 왼손 교정 로그](https://github.com/eliizavetas/agentic-tactile-vla/blob/00fa8f8beb532d866c9efb416de5bb5a3983d9ec/data/raw/ramp_left_20260819_022049.csv)를 내려받아 `python cap_pnp/replay_grasp.py ramp_left_20260819_022049.csv`로 재생할 수 있다. 58개 교정 구간 중 위치만으로 2개, 기록된 모터 신호까지 쓰면 18개에서 세 손가락 이상의 지지 근거가 검출됐다. 교정 구간별 검출 수이며 이 파일에 집기·놓기 성공 여부는 없다. 실기 Touch 값과 MuJoCo 토크에 이 모터 신호의 임계값을 적용하지 않는다.

### 동작과 검증 범위

머리 RGB-D에서 AprilTag 0과 1을 검출한다. 쟁반 태그 중심은 윗면 중심에서 전방 75 mm, 좌측 115 mm다. 깊이로 태그 중심을 구하고 태그 두께 0.6 mm를 보정한다. `--gt_servo`는 비교용으로 손잡이 접근에 시뮬레이터의 쟁반 자세를 쓴다.

캔을 옮길 때 손잡이 캡보다 높게 들어 올린다. 양손 대기 자세까지는 별도 MuJoCo 데이터에서 각 관절 경로를 41점씩 검사한다. 책상, 테두리, 기둥 또는 캡에 닿으면 더 넓은 경로를 시도한다. 실제 접촉을 의도한 마지막 수평 삽입과 손가락 닫기는 검사 구간에서 제외한다. 각 기둥에 두 개 이상의 손 링크가 닿은 뒤 골반 고정을 풀고 2초에 걸쳐 팔 목표와 중력 보상을 보행 정책으로 전환한다. 쟁반과 캔은 접촉으로만 지지된다.

시뮬레이션 전용이다. CaP 구간은 골반 고정과 환경 이동으로 기본 보행을 대신한다. 캔을 쥘 때는 기본 `CHAIN_NOSLIP=20`이며 놓기 동작 및 양손 삽입부터 보행 종료까지는 0이다. SteadyTray 정책에 들어가는 캔 관측은 시뮬레이터 자세로 계산한다. 실제 로봇의 카메라 지연, 촉각 판정, 제어기 전환을 검증하지 않았다.

## 기존 단일 팔 실험

- 환경: conda `g1_deploy` (Python 3.11.18, mujoco 3.2.6, numpy 2.4.6, scipy 1.17.1, opencv 5.1.0, apriltag), 헤드리스(EGL)
- 모든 평가는 시드 고정이다. 같은 명령이면 같은 배치, 같은 결과가 나온다.
- **하드웨어에서는 아직 실행하지 않았다.** 실기 경로는 dry-run(모터 명령 없음)까지만 확인했다. 아래 "실기 전 확인 항목"을 참고한다.

## 구성

| 파일 | 역할 |
|---|---|
| `task_config.py` | 물리 셋업의 단일 기준. 태그 ID와 크기, 캔·트레이 치수, 트레이 태그 위치, 책상, 서 있는 자세 |
| `grasp_config.py` | 측면 power grasp 파라미터와 손 자세 순서(손 실험 환경 스윕으로 선정) |
| `build_scene.py` | MuJoCo 씬. G1 29-DoF(골반 고정) + 관절 있는 Revo2 오른손(공식 URDF, 6 구동 DoF, mimic → equality) + 책상, 트레이, 캔 + 머리 D435 카메라(SteadyTray `d435_camera_frame` 위치) |
| `robot.py` | sim 로봇. 중력 보상 PD, 손바닥 6D IK(허리 yaw/pitch는 10배 비용, 앞숙임만 허용), min-jerk 직선 이동, 접촉 감지 하강, 손 제어, 촉각, 렌더링 |
| `perception.py` | AprilTag → 캔·트레이 포즈. 입력은 (영상, K, 카메라 월드 포즈)이고 sim과 실기가 같은 코드를 쓴다 |
| `api.py` | **CaP API.** LLM 프로그램이 부를 수 있는 함수 전부이고, 모든 호출을 trace로 남긴다 |
| `cap.py` | 프롬프트(`prompts/cap_system.md`), LLM 백엔드(Anthropic API 또는 저장 프로그램 재생), AST 정적 검사, 샌드박스 실행 |
| `programs/pick_can_place_tray.py` | 엄지 접근 감시와 재시도를 포함한 기본 단일 팔 프로그램 |
| `programs/generated/gen_promptonly_subagent.py` | **도구와 파일 접근 없이 프롬프트만 받은 별도 LLM 인스턴스가 생성한 프로그램**(프롬프트 충분성 검증용) |
| `run_cap.py` | sim 실행과 평가(배치 무작위화, 도메인 무작위화, ground truth 판정) |
| `hand_lab.py`, `sweep_grasp.py` | 손만 있는 실험 환경(mocap Revo2)과 그립·놓기 파라미터 스윕 |
| `reach_map.py` | 캔 위치와 놓는 지점의 도달 가능 영역(실기 책상 표시용) |
| `real_robot.py`, `run_real.py` | 실기 백엔드(`rt/arm_sdk` + Revo2 어댑터 + RealSense). **미검증** |

## 동작 순서 (기준 프로그램)
1. `go_ready()`로 손을 가슴 앞으로 든다. 관절 공간 이동이라 책상 모서리를 피한다.
2. `detect('tray')`, `detect('can')`으로 머리 카메라에서 태그를 인식한다.
3. `plan_side_grasp`로 접근 방향을 30~100° 중 도달 가능한 것으로 고른다. 손바닥은 캔 옆면을 향하고, 손가락은 수평, 엄지는 위다.
4. `set_hand('pre_grasp')`로 엄지를 opposition 1.5 rad로 미리 돌려 캔 앞쪽의 벽처럼 둔다. 그다음 손바닥 법선 방향으로 접근하는데, 인식 오차에 대비해 캔 표면보다 1.4 cm 더 깊게 누른다.
5. `wrap`(네 손가락 1.1 rad) 다음 `squeeze`(엄지 굽힘 0.6 rad)로 잡고, `is_grasped()`(촉각: 엄지 + 2손가락 이상)를 확인한다. 실패하면 한 번 재시도한다.
6. 수직으로 10 cm 든 뒤 `register_held`로 머리 카메라에서 캔 윗면 태그를 다시 보고, 손 안 캔의 위치와 축을 측정한다. 태그가 가려지면 공칭값을 쓴다.
7. `plan_place`로 트레이 위에서 도달 가능한 빈 지점을 고른다(손바닥 yaw ±30° 탐색, 손 안 기울기 보정을 단계적으로 시도).
8. `lower_until_contact()`로 천천히 내리다가, 관절 엔코더 FK 기준 손바닥 지연이 6 mm를 넘으면 접촉으로 판단한다.
9. `release_object()`로 놓는다(검증된 순서): 2 cm 누름 → 엄지 굽힘을 편다 → 손가락을 편다 → 2 cm 더 내림 → 손바닥을 1.5 cm 뗌 → 손목 쪽으로 4 cm 뺌 → 엄지 opposition을 편다 → 7 cm 물러남.
10. `go_home()` 후 `on_tray()`(비전)로 결과를 확인한다.

## 결과 (최종, `results/final_*.json`)

| 프로그램 | 조건 | 성공 | 실패 내역 |
|---|---|---|---|
| 기준 | 공칭 배치, 시드 0, 30회 | **29/30 (97%)** | 도달 경계 1 |
| 기준 | 공칭 배치, 시드 1, 50회 | **47/50 (94%)** | 손 안 회전 후 넘어짐 2, 운반 중 낙하 1 |
| 기준 | 질량 80~200 g, 마찰 0.6~1.0, 인식 노이즈 5 mm, 시드 2, 50회 | **47/50 (94%)** | 도달 경계 2, 낙하 1 |
| 기준 | 질량 200~350 g, 시드 3, 30회 | 26/30 (87%) | 잡기 실패 1, 낙하·넘어짐 3 |
| 생성(프롬프트만) | 공칭 배치, 시드 0, 30회 | **30/30 (100%)** | — |
| 생성(프롬프트만) | 무작위화, 시드 2, 50회 | 41/50 (82%) | 가벼운 캔 낙하·넘어짐 6, 도달 경계에서 잡기 2회 실패 3 |

- 배치 무작위화: 캔·트레이 ±4 cm, 트레이 yaw ±15°. 판정은 ground truth(트레이 위, 기울기 10° 이하, 손 비접촉).
- 인식 정확도(sim 렌더 + apriltag): 캔 중심 3~6 mm, 트레이 중심 5~7 mm, 트레이 yaw 0.3° 이하.
- 손 실험 환경: 잡기+놓기 21/21(질량 3종 × 인식 오차 7종).
- 재현성: `record_episode.py`로 평가 에피소드를 다시 실행하면 같은 결과가 나온다(확인함).
- 영상: `videos/demo_nominal.mp4`, `videos/dr_seed2_ep0_success.mp4`, `videos/seed1_ep15_fail_tip.mp4`. 요약 페이지: `report/index.html`.

## 개발 중 발견한 것 (실기에도 해당)
- **Revo2 공식 URDF에서 엄지 근위 마디의 메시는 `*_visual_link` 하나뿐이다.** visual 메시를 충돌에서 빼면 엄지가 물체를 통과한다. 12/04 트레이 거치 비교(`sim2sim_eval/eval_tray_mount.py`)도 같은 방식으로 빼서 엄지 근위 마디 충돌이 없었다. 손바닥 위 트레이 결과에 미치는 영향은 작을 것으로 보이지만 확인이 필요하다.
- 손바닥의 실제 면은 손가락 뿌리 근처에서 손 프레임 x=0.014이다(박스 추정치 0.022보다 8 mm 안쪽). 손바닥이 닿지 않으면 캔이 손 안에서 돈다.
- 손가락만 먼저 감으면 캔이 손목 쪽으로 밀려 엄지 기저부에 끼므로, 엄지를 먼저 opposition으로 세워야 한다.
- 손을 펴면서 엄지 opposition을 바로 풀면 엄지가 캔 윗부분을 들어 넘어뜨린다. 그래서 `release_object` 순서가 필요하다.
- 기울어진 캔은 윗면 태그에서 수직으로 반 높이를 빼면 중심이 틀린다. 태그 법선(캔 축)을 따라 계산해야 한다(`perception.object_from_tag`).
- 놓는 높이는 공칭값이 아니라 접촉으로 찾아야 한다(compliant 팔에서는 목표 높이와 실제 접촉 높이가 7 mm 이상 차이 난다).
- G1 팔만으로는 책상(높이 0.70 m) 위 작업 공간이 매우 좁다. 허리 yaw/pitch(앞숙임 ≤0.35 rad)를 써야 한다. `arm_sdk`가 허리를 함께 제어한다.

## 남은 한계
- 운반 중 손 안에서 캔이 손바닥 법선 축으로 회전한다(약 16° → 25~30°). 이 상태로 내려놓으면 넘어지는 실패가 남아 있다. 완전 수직 보정은 손목 관절 한계 때문에 대부분 닿지 않는다.
- 캔 질량이 200 g을 넘으면 운반 중 미끄러짐이 늘어난다. sim 손가락 토크 상한(구동 관절당 1.5 Nm)은 가정값이므로 실제 Revo2 그립력으로 다시 확인해야 한다.
- 하체는 sim에서 고정했다. 실기에서는 Unitree 기본 균형 제어기(서 있는 loco 모드)가 허리 앞숙임과 팔 반력을 견딘다고 가정한다.
- 단일 팔 실험의 외부 모델 경로(`--backend anthropic`)는 서버에 API 키가 없어 실행하지 못했다. 대신 프롬프트만 받은 별도 LLM 인스턴스가 쓴 프로그램으로 프롬프트가 충분한지 검증했다.

## 실물 셋업 (task_config.py와 반드시 일치)
- **캔**: 원통 Ø64 × 120 mm(355 ml 캔 크기), **질량 80~200 g 권장**(빈 캔에 무게 추를 넣거나 3D 프린팅). 뚜껑 중앙에 tag16h5 **ID0, 검은 사각형 40 mm**(흰 여백 1칸 포함 53 mm, 평평하게).
- **트레이**: 254 × 352 × 16 mm(SteadyTray 판). 트레이 중심에서 (+85 mm 앞, +125 mm 왼쪽)에 tag16h5 **ID1, 검은 사각형 50 mm**를 붙인다. 인쇄된 태그의 '위쪽'이 트레이 +x(로봇에서 먼 쪽)를 향하게 한다.
- **책상**: 높이 0.70 m, 앞 모서리는 로봇 골반에서 0.24 m 앞.
- **배치**: 캔과 트레이는 `results/reach_map.png`의 초록 영역 안에 둔다(공칭값: 캔 (0.40, -0.22), 트레이 중심 (0.45, 0.10)).
- 태그 PDF: `deploy/real_world/make_tag_pdf.py --tag_id 0 --size_mm 40`, `--tag_id 1 --size_mm 50`

## 실기 전 확인 항목 (VERIFY)
1. `real_robot.Revo2Adapter`의 BrainCo SDK 호출(위치 명령, 위치 읽기, Touch 센서 임계값)과 rad ↔ SDK 단위 변환
2. Revo2를 손목에 장착한 방향이 sim(`build_scene.py`: 손 x = 손목 z, 손 y = 손목 -y)과 같은지
3. 머리 D435i의 실제 외부 파라미터(torso → camera). 기본값은 SteadyTray `d435_camera_frame`이므로 체커보드 등으로 확인한다.
4. `arm_sdk` PD 게인(낮게 시작)과 허리 앞숙임 시 균형(로봇은 서 있는 loco 모드, 속도 명령 0)
5. dry-run: `python cap_pnp/run_real.py --iface <if> --dry-run`으로 카메라, 인식, 계획 출력을 확인한다(모터 명령 없음).

## 재현
```bash
conda activate g1_deploy; cd <repo>; export MUJOCO_GL=egl
python cap_pnp/build_scene.py                               # assets/scene.xml
python cap_pnp/sweep_grasp.py                               # 그립 스윕 -> results/grasp_sweep_can.json
python cap_pnp/run_cap.py --video demo.mp4                  # 공칭 배치 1회 + 영상
python cap_pnp/run_cap.py --episodes 30 --seed 0 --out cap_pnp/results/final_ref_seed0.json
python cap_pnp/run_cap.py --episodes 50 --seed 2 --dr --out cap_pnp/results/final_ref_dr_seed2.json
python cap_pnp/run_cap.py --program cap_pnp/programs/generated/gen_promptonly_subagent.py --episodes 30 --seed 0
python cap_pnp/run_cap.py --backend anthropic --model <model-id>   # ANTHROPIC_API_KEY 필요
python cap_pnp/reach_map.py
```
