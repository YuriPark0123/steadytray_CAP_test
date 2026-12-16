# 임시 인수인계: 손잡이 쟁반 단계 + 배치 일반화 (2026-12-17, 작업 중단 시점)

`HANDOFF.md`(12-16, 평판 쟁반 CaP까지)의 다음 단계다. 이 브랜치(`handle-cap-clutter`)에만 있는 작업을 정리했다.
아직 끝난 작업이 아니다. 아래 5의 "다음에 할 일"부터 이어서 하면 된다.

## 1. 목표 (사용자 요구사항)
1. 오른손으로 태그 ID0 물체(캔)를 옆에서 잡아 태그 ID1 쟁반(손잡이 2개) 위에 세워 놓는다.
2. 양손으로 손잡이를 쥐고 쟁반을 들어, SteadyTray 보행 정책이 받는 자세(쟁반 중심 = pelvis 기준 (0.393, 0, 0.011) m)로 가져온다.
3. **일반성**: 배치(캔·쟁반 위치와 방향)가 바뀌고 주변이나 쟁반 위에 다른 물건이 많아도 동작해야 한다.
   - 상위 계획(CaP 프로그램)과 API 틀은 유지한다.
   - 인식은 ID0/ID1 태그 + 저장된 물체 모델(치수, CAD)의 관계로 한다.
   - 다른 물건은 피해서 놓는다.

## 2. 저장소와 데이터 위치
| 무엇 | 위치 |
|---|---|
| SteadyTray 원본(정책 체크포인트는 Git LFS) | github.com/AllenHuangGit/SteadyTray |
| 평판 쟁반 CaP, 실기 백엔드, sim2sim 연구, `HANDOFF.md` | 이 저장소 `main` (`e5e311d`) |
| 손잡이 CAD·사양(동료 작업) | 이 저장소 `handle-post-spec` (`e62d54a`): `handle/README.md`, STL |
| **이 문서의 작업** | 이 저장소 `handle-cap-clutter` (`handle-post-spec` 위) |
| 다른 동료 브랜치(아직 합치지 않음, 내용 미확인) | 이 저장소 `cap-real-depth-walk` (`43e0029`): "Revo2 adapter, depth-based sizing, walking approach". `real_robot.py`의 Revo2 어댑터, 깊이 사용 부분이 이 브랜치와 겹칠 수 있다. 합칠 때 충돌 확인 필요 |
| 영상·결과(공개) | HF dataset `yrpark/steadytray-sim2sim-eval`: `cap_handle/`(README; `v3_1f1c3d7/`에 4.4 수정 후 공칭 + 방해물 성공 영상 4개와 방해 물체를 건드린 2개, 폴더 바로 밑은 일반화 전 코드의 참고 영상), `real_world/`(태그 PDF 포함 실기 키트) |

## 3. 새 서버에서 재개
```bash
git lfs install
git clone https://github.com/YuriPark0123/steadytray_CAP_test.git SteadyTray && cd SteadyTray
git checkout handle-cap-clutter
export CMAKE_POLICY_VERSION_MINIMUM=3.5                    # apriltag 0.0.16은 CMake 4에서 이것 없이 빌드 실패
conda env create -f cap_pnp/environment_g1_deploy.yml      # 이름 g1_deploy (MuJoCo 3.2.6, CPU torch, apriltag, scipy, cv2)
conda activate g1_deploy; export MUJOCO_GL=egl               # 화면 있으면 glfw
cd cap_pnp
# 공칭 배치 1회 + 영상 (scene.xml은 처음 실행 때 자동 생성; 장면을 바꿨으면 assets/scene.xml 지우기)
python run_cap.py --program programs/pick_can_place_tray_lift.py --video ../out_nominal.mp4 --out results/tmp.json
# 방해 물체가 있는 무작위 배치 1회 (seed로 재현)
python run_cap.py --program programs/pick_can_place_tray_lift.py --clutter --seed 5 --video ../out_c5.mp4 --out results/tmp.json
# 무작위 배치 평가 (병렬, 1 에피소드 약 3-5분)
python run_cap.py --program programs/pick_can_place_tray_lift.py --clutter --episodes 12 --seed 100 --workers 12 --out results/x.json
```
- 설치 주의:
  - yml의 pip 항목 첫 줄에 PyTorch CPU 인덱스(`--extra-index-url https://download.pytorch.org/whl/cpu`)를 넣어 두었다. 없으면 `torch==2.7.0+cpu`가 설치되지 않는다.
  - `apriltag`는 CMake 4에서 `CMAKE_POLICY_VERSION_MINIMUM=3.5`가 있어야 빌드된다(위 명령에 포함).
- 쟁반 종류는 환경변수 `CAP_TRAY`로 고른다. 기본값 `handle`은 손잡이 쟁반, `flat`은 평판 쟁반(12-16 결과)이다.
  - `flat`은 이번 변경(왼손 추가, 관절 인덱싱 등) 뒤에 다시 돌려보지 않았다. 12-16 결과를 그대로 재현하려면 `main`을 쓴다.
- GPU 공유 서버에서 EGL 오류("framebuffer not complete")가 나면 워커 수를 줄인다.
- 실기 PC에는 `unitree_sdk2py`, `pyrealsense2`, BrainCo SDK가 추가로 필요하다(어디에도 포함 안 됨).

## 4. 지금 상태

### 4.1 동작 확인된 것
**12-17 후반 수정(4.4) 뒤 공칭 배치 1회** (서버 B): 성공. 캔은 손 안에서 23.5° 기운 채 잡혔고(이제 `inspect_held`가 잰다), 놓은 뒤 쟁반 대비 0.1°로 섰다. 최종 쟁반 기울기 0.74°(정답), 들고 있는 자세 목표와의 오차 2.8 cm. 결과 `results/handle_lift_nominal_v3.json`.

아래 표는 4.4 수정 **전** 커밋(`86aae0a`)의 공칭 결과다.

**`86aae0a` 공칭 배치 1회**: 성공(`program_ok`, `success_lift` 모두 true). 12-17에 두 서버에서 확인했다.

"정답"은 시뮬레이터가 아는 실제 값(`run_cap` 결과 JSON), "측정"은 프로그램이 카메라·관절로 잰 값(trace)이다.

| 항목 | 종류 | 서버 A(작성 서버) | 서버 B(재개 서버) |
|---|---|---|---|
| 캔 놓기 후 쟁반 대비 기울기 | 정답 | 0° | |
| 들기 직후 기울기 (`lift_tray` → `tilt`) | 측정 | 1.27° | 1.21° |
| 최종 쟁반 기울기 (`tray_tilt`) | 정답 | 1.36° | 1.27° |
| 최종 쟁반 기울기 (마지막 `level_tray` → `after`) | 측정 | 1.41° | 1.35° |
| 들고 있는 자세 목표와의 오차 (`carry_err`) | 정답 | 2.7 cm | 2.7 cm |

두 서버 사이에 0.06–0.09° 차이가 있고 원인은 확인하지 않았다. 측정과 정답의 차이는 두 서버 모두 약 0.05–0.08°다.

정상 동작이지만 오해하기 쉬운 것:
- `move_tray_to`가 `ok: False`를 반환한다. 목표 높이가 이 손 자세에서 팔이 닿는 한계보다 약 2.5–3 cm 높기 때문이다(성공 판정 1.5 cm).
  - 이동 중 쟁반이 약 6.5°까지 기울고, 이어지는 `level_tray()`가 1.4°로 되돌린다.
  - 프로그램은 이 반환값으로 실패 처리하지 않는다.
- (`86aae0a`까지) 공칭 배치에서 `inspect_held()`가 캔을 보지 못했다(`seen: False`). 4.4에서 고쳤다.

**재현되지 않는 기록**: HF `cap_handle/`의 영상과 `results/handle_lift_nominal.json`(쟁반 기울기 0.14°, 오차 3.3 cm)은 일반화 변경 **전** 코드로 낸 것이다. 그 코드는 커밋으로 남아 있지 않아 같은 수치를 다시 낼 수 없다. 흐름을 보는 참고 자료로만 쓴다.

평판 쟁반 CaP(`main`, "30개 중 29 성공")는 이 브랜치에서 다시 돌리지 않았다.

### 4.2 일반화 변경 (진행 중)
- **장애물 인식** (`perception.obstacles_from_depth`): 머리 D435 깊이 → 점군 → 책상 영역 → 다음 점들을 지운다:
  - 쟁반(태그 + CAD: 바닥, 테두리, 손잡이)
  - 캔(태그 + 치수)
  - 로봇 팔(관절값 → 캡슐)

  남은 점은 1 cm 격자의 연결 성분으로 묶어 상자로 만든다. 다른 ID 태그(2–5)는 태그 인식 단계에서 무시된다. 시험 배치에서 보이는 방해 물체 4/4를 찾았고 0.06 s/frame이다. 시야 밖 물체는 못 찾는다.
- **계획 장면** (`robot.set_planning_scene`, `robot.clearance`):
  - 인식한 장애물, 쟁반 테두리·손잡이, 손에 든 캔을 물리·렌더링 없는 슬롯 형상(`plan_box_*`, `plan_cyl_*`, `plan_held`)에 배치한다.
  - 팔·손 메시와의 실제 거리를 `mj_geomDistance`로 잰다.
  - 시뮬레이터의 정답 상태는 읽지 않으므로 실기 운동학 트윈에서도 같은 코드가 돈다.
- **API 추가와 변경** (`api.py`, `cap.py` 허용 목록에도 추가):
  - `detect_obstacles()` → `[{centre, half, on}]`
  - `plan_side_grasp(can, obstacles=)`: 접근 각도 60/75/45/90/30/100°. 경로, 접근 자세, 잡는 자세, 들기 자세의 간격을 검사한다. 접근 자세에서 캔이 보이는 후보를 우선하고, 검사한 관절 자세로 관절 공간 이동한다(`Pose.q`).
  - `refine_grasp(plan)`: 접근 자세에서 캔이 보이면 다시 인식해서 잡는 위치를 보정한다.
  - `inspect_held()`: 잡은 캔을 머리 카메라 앞(손바닥 (0.42, −0.16, 0.93))으로 가져와 손 안의 위치와 기울기를 재고 `held`에 저장한다. 프로그램은 손 안 기울기 35° 또는 어긋남 3 cm를 넘으면 내려놓고 다시 잡는다(4.4에서 20° → 35°).
  - `plan_place(tray, name, obstacles=)`:
    - 쟁반 물체 구역(`task_config.PLACE_ZONE`)에서 장애물로부터 캔 반지름 + 2 cm 떨어진 지점만 후보로 둔다.
    - 높은 경유점 → 위쪽 → 놓는 위치를 연쇄 IK로 풀고, 그 관절 자세와 관절 보간 경로의 간격을 검사한다.
    - 결과에 `q_transit`, `q_above`가 들어간다.
  - `approach_place(plan)`: 위의 검사한 관절 자세로 이동한다(경로에 따라 팔 자세가 달라져 손목이 손잡이를 치던 문제의 해결책).
  - 손잡이 단계:
    - `plan_tray_grasp(tray, obstacles=)`, `go_ready_both()`, `grip_handles(plan)`
    - `lift_tray(h)`: 카메라로 높이·기울기를 재며 보정하는 폐루프
    - `level_tray()`, `move_tray_to(pos)`: 측정 관절값 기반 폐루프
    - `carry_tray_target()`, `move_palms()`, `move_palms_relative()`, `handles_grasped()`, `tray_pose_in_hands()`
  - 들고 있는 쟁반은 태그가 너무 비스듬히 보여 오차가 크다(높이 2–3 cm). 그래서 `detect('tray')`는 측정 관절값 + 쟁반 위 캔 태그의 축으로 추정한다.
- **평가** (`run_cap.py --clutter`):
  - 쟁반 ±3 cm / ±10°, 캔 ±3 cm
  - 책상 위 방해 물체 3–6개, 쟁반 위 0–2개(40%는 다른 ID 태그)
  - 정답 판정 항목: `success_lift`(캔이 쟁반 위, 쟁반 들림, 기울기 < 5°, 양손 쥠), `success_clean`(+ 방해 물체를 1.5 cm 넘게 움직이지 않음)

### 4.3 최근 평가: `results/handle_clutter_eval12_s100.json` (12개, seed 100)
`success_clean` 1/12. 실패 원인:

| 개수 | 원인 | 짐작 |
|---|---|---|
| 7 | `plan_side_grasp`: 모든 접근 각도가 막힘으로 판정 | 검사가 지나치게 보수적일 가능성이 크다. 공칭에서 잘 되던 60°도 막힘. 후보는 `_path_clear`(현재 관절 → 접근 자세의 관절 보간을 8점 샘플, 간격 ≥ 1 cm), 장애물 상자 여유(+5 mm, 위 +1 cm), 깊이 노이즈로 커진 상자 |
| 2 | 손 안에서 캔이 26° 기운 채 놓을 위치 없음 | 캔이 오른쪽 끝(y ≈ −0.245)이면 잡힌 상태가 나쁘다. 그 상태로는 쟁반 중앙에 손이 닿지 않는다 |
| 2 | 손잡이에 손이 닿지 않음(IK 오차 4–6 cm) | 쟁반 yaw ±10°에서 한쪽 손잡이가 멀어진다 |

### 4.4 12-17 후반: 잡기 막힘 진단과 수정 (서버 B)
4.3의 "잡기 막힘" 7개를 같은 배치로 재현해, 막힌 자세마다 계획 형상과의 거리와 **시뮬레이터 실제 물체와의 거리**를 함께 쟀다. 짐작(검사가 지나치게 보수적)은 대부분 틀렸다.

| 4.3 ep | 막힌 이유 | 실제로 부딪히나 |
|---|---|---|
| 0, 11 | 쟁반 오른쪽 테두리 점이 장애물로 남은 **가짜 상자**(y ≈ −0.15, 테두리 높이)에 손목이 걸림 | 아니요 → 수정 1 |
| 5 | 캔 뒤 실제 물체에 접근 자세(10 cm 뒤)가 겹침. 5 cm 뒤면 34 mm 떨어짐 | 예, 10 cm일 때만 → 수정 2 |
| 2, 10 | 캔 뒤 실제 물체 + 잡는 자세의 손목이 테두리에 6–7 mm 파고듦 | 예(배치가 불가능에 가까움) |
| 9 | 캔이 쟁반에 가까움(y −0.20), 손목이 테두리에 8 mm 파고듦 | 예 |
| 3 | 45°는 테두리 접촉, 60°는 IK 9.1 mm로 경계 | 예/경계 |

75°, 90°, 100° 후보는 이 배치들에서 IK 오차 14–190 mm로 거의 쓰이지 않는다. 0°, 15°를 넣어 봤지만 닿지 않거나 충돌해서 넣지 않았다.

**수정 (모두 `cap_pnp/`)**
1. `perception.tray_mask` 여유: 바깥 15 → 30 mm, 테두리 위 12 → 25 mm(`TRAY_MASK_OUT`, `TRAY_MASK_RIM_Z`). 깊이 노이즈와 태그 거리 편향으로 테두리 점이 바깥 ~3 cm, 위 ~2 cm까지 퍼진다. 24개 배치(seed 100 + 200)에서 가짜 상자 5 → 0, 보이는 실제 물체 102/102 그대로 검출.
2. `plan_side_grasp`: 각도마다 접근 거리 10 → 7 → 5 cm 순서로 시도(가장 긴 안전한 거리 사용).
3. `inspect_held`: 버그 두 개.
   - 잡은 손목 방향 그대로면 캔 윗면 태그가 카메라 반대쪽을 보거나(손 안 기울기 ~25°), IK가 허리를 돌려 캔이 화면 밖으로 나간다 → **한 번도 못 봤다**. 이제 캔 축을 카메라 쪽으로 60% 돌린 자세 + 기울인 변형 + 위치 3개 중, FK로 "화면 안 + 태그를 보는 각도"를 예측해 좋은 순서로 최대 4개 시도한다. 측정은 정답과 1–3 mm, 축 0.01 이내.
   - 측정 뒤 손목을 원래(잡을 때) 방향으로 되돌린다(`plan_place`가 현재 방향을 기준으로 계획하므로). `tilt_deg`는 이제 **손 안** 기울기(계획한 잡기 대비)다.
4. `plan_place` 점수 기준 0.02 → 0.03(`PLACE_MAX_SCORE`, 놓는 자세 + 8 cm 위 자세의 IK 오차 합). 실제 손 안 자세를 쓰면 공칭도 0.0202로 떨어졌다. 0.03으로 실행하면 캔이 0.1°로 선다.
5. 프로그램 다시 잡기 기준: 손 안 기울기 20° → 35°. 지금 잡기는 **매번 23–29° 기울고 공칭 오프셋보다 ~25 mm 어긋난다**(측정으로 확인). 20°면 매번 다시 잡다가 3번 만에 실패한다.

**평가 (12개씩, `results/handle_clutter_eval12_*`)**

| | `86aae0a` | 수정 후 |
|---|---|---|
| seed 100 `success_lift` / `success_clean` | 1/12 / 1/12 | 5/12 / 3/12 |
| seed 200 (수정에 쓰지 않은 배치) | 1/12 / 1/12 | 1/12 / 1/12 |
| seed 200 실패: 잡기 막힘 / 놓을 곳 없음 / 손잡이 | 8 / 4 / 0 | 4 / 5 / 2 |

seed 100 수정 후 실패 9개: 손잡이 닿지 않음·막힘 4, 잡기 막힘 2(ep 2, 10, 실제 충돌), 들었지만 방해 물체를 건드림 2(ep 0, 6: `clutter_moved` [4], 원인 미확인), 놓을 곳 없음 1.

### 4.5 동료 브랜치 `cap-real-depth-walk` 합침 (12-17, 서버 B)
`43e0029`(Revo2 어댑터, 깊이 사용, 걷기)를 이 브랜치에 합쳤다.
- 그대로 들어온 것: 실제 Revo2 오른손 어댑터(bc-stark-sdk 2.x, FTDI if00, 0x7F, 로봇에서 열림 확인), RealSense 열기 재시도, 깊이로 태그 위치(인쇄 크기 무관), 깊이로 캔 크기·책상 앞 모서리, `walk()`/`approach()`, 걷기 뒤 오래된 인식값 거부(epoch), `tools/cap_perception_check.py`(읽기 전용), `tools/cap_hand_test.py`(손만).
- 합치며 정한 것:
  - 쟁반: 깊이·색 외곽 측정(`measure_tray`)은 **평판 쟁반 + 깊이**일 때만 쓴다. 손잡이 쟁반은 항상 태그 + CAD(3차원 자세, 손잡이 축). 외곽 측정에는 손잡이 위치가 없다.
  - 왼손: 같은 어댑터에 `side="left"`. 포트/ID는 **확인 안 됨(VERIFY)**: 기본 FTDI if01, 0x7E. `REVO2_LEFT_PORT`, `REVO2_LEFT_ID`로 바꾼다. 연결 시 손 종류(left/right)를 SDK 정보로 확인하고 다르면 멈춘다.
  - `cap_hand_test.py`에 `--side left`, `--handle`(손잡이 쥐기 자세), `--port`, `--id` 추가.
- 확인: 합친 뒤 시뮬레이션 결과가 합치기 전과 같다(손잡이 공칭 성공, seed 100 5/12·3/12 같은 실패 목록). 평판 쟁반 공칭(`CAP_TRAY=flat`, `pick_can_place_tray.py`) 성공. 실제 로봇 백엔드(`G1Revo2Real`, dry-run)를 카메라만 시뮬레이션 렌더로 바꿔 손잡이 프로그램의 캔 단계와 손잡이 단계 API를 모두 호출해 오류 없음(API가 쓰는 로봇 함수 24개 중 시뮬레이션 전용 2개 외 모두 있음).

### 4.6 실기 실행 순서 (손잡이 쟁반 CaP)
로봇 PC(또는 머리 D435와 Revo2가 연결된 PC)에서. 각 단계가 끝나야 다음으로 간다.
```bash
# 0) 환경: 3장의 g1_deploy + 실기 SDK
pip install bc-stark-sdk pyrealsense2        # aarch64에서 pyrealsense2 휠이 없으면 Unitree 이미지의 librealsense
# unitree_sdk2py: Unitree 저장소에서 설치 (deploy/real_world/README.md)
cd cap_pnp
# 1) 손만 (팔·다리 명령 없음). 오른손 캔 잡기, 그다음 양손 손잡이 쥐기 자세
python tools/cap_hand_test.py
python tools/cap_hand_test.py --handle
python tools/cap_hand_test.py --side left --handle      # 포트/ID 다르면 --port /dev/serial/by-id/... --id 0x7E
#    확인: 명령/측정 각도 일치, squeeze/h_grip에서 is_grasped() True가 나오는 TOUCH_THRESHOLD(raw 값 출력)
# 2) 인식만 (아무것도 안 보냄). 캔(ID0 40 mm)·쟁반(ID1 50 mm) 위치를 줄자와 비교
python tools/cap_perception_check.py --net eth0 --save /tmp/view.png
# 3) 전체 프로그램 dry-run: 모터 명령 없음, 실제 카메라로 인식·장애물·계획만
python run_real.py --iface eth0 --dry-run --program programs/pick_can_place_handle_tray.py
# 4) 실제 실행: 서 있는 loco 모드, 속도 0, e-stop. 처음엔 방해 물체 없이 공칭 배치(캔 (0.40, -0.22), 쟁반 (0.41, 0.08))
python run_real.py --iface eth0 --program programs/pick_can_place_handle_tray.py          # 손잡이 없이: 캔 단계만
python run_real.py --iface eth0 --left-hand --program programs/pick_can_place_tray_lift.py  # 손잡이 + 왼손 확인 뒤
```
- 결과(모든 API 호출 기록)는 `results/real_<시간>.json`.
- 시뮬레이션에서 아는 위험: 캔이 손 안에서 23–29° 기울어 잡힌다(확인 단계가 재서 보정). 들고 있는 자세는 목표보다 2.5–3 cm 낮고, 옮기는 중 쟁반이 6.5°까지 기울었다가 보정된다. 머리 카메라는 잡기 마지막 ~10 cm에서 캔을 못 본다.
- 팔 PD 이득(`real_robot.py` KP/KD)은 VERIFY: 부드럽게 시작.
- 들고 난 뒤 SteadyTray 보행 정책으로 넘기는 연결은 아직 없다(시뮬레이션에서도 미시험).

### 4.7 ID0 물체 크기를 바꿔 본 결과와 실기 안전 수정 (12-17, 서버 B)
실기처럼 프로그램은 기본 캔만 알고 시작하고, 깊이로 크기를 잰다(시뮬레이션 카메라도 항상 깊이를 준다). 공칭 배치, 반지름 2.8/3.2/3.8/4.4/4.8 cm × 높이 12/20 cm × 150/450 g, 20개. 결과 `results/handle_object_size_sweep.json`.
- 깊이 크기 측정: 반지름 ±1 mm, 높이 ±1 mm(한 건 9 mm).
- **고친 버그**: `detect_obstacles()`가 크기를 재기 전(기본 캔 모델)으로 물체를 지워, 20 cm 물체의 윗부분과 r ≥ 4.4 cm의 가장자리가 물체 위 "장애물"로 남아 모든 접근이 막혔다(20개 중 16개). 이제 `detect_obstacles()`도 먼저 깊이로 크기를 잰다.
- 수정 뒤: 끝까지 성공은 r 2.8 cm·12 cm(150, 450 g)와 r 3.2 cm·12 cm·450 g뿐(3/20). 나머지는 잡기·확인까지 가고 **놓을 때 쓰러진다**(쟁반 대비 ~90°) 또는 r ≥ 4.4 cm는 잡다가 넘어뜨린다.
- 원인: 물체가 손 안에서 무게로 돈다. 공칭 캔: 쥘 때 6° → 10 cm 들면 12° → 0.93 m 20° → 확인 자세 25°. 기운 채로 내려놓으면 작은 캔은 다시 서지만 크거나 높은 물체는 넘어진다. 손가락·엄지 목표 각도를 더 굽혀도(1.1 → 1.41, 0.6 → 1.0) 기울기는 거의 같다(r 4.8 cm만 52 → 28°): 접촉에서 멈추므로 쥐는 힘이 늘지 않는다.
- 실기에서는 손 힘·마찰이 달라 결과가 다를 수 있다. `tools/cap_hand_test.py`로 실제 물체를 쥐고 흔들어 보는 것이 먼저다.

**손잡이가 아직 없는 실제 쟁반**: 손잡이는 인식하지 않고 쟁반 태그 + CAD로 위치를 계산한다. 캔 단계는 없는 기둥을 피해 계획할 뿐 동작은 같다(시뮬레이션에서 기둥을 뺀 쟁반으로 확인: 캔 놓기 성공). 손잡이 단계에서는 빈 공중을 쥐고 `handles_grasped()` False → 1회 재시도 → `fail`. 쟁반 크기와 태그 위치는 설정(350 × 470 mm, 30 mm 45° 테두리, 태그 (0.105, 0.160))과 같아야 한다.

**실기 실행 수정**
- `programs/pick_can_place_handle_tray.py`: 손잡이 쟁반 프로그램의 캔 단계만(손잡이·왼손 불필요). 손잡이 없는 지금은 이것으로 실험한다.
- `run_real.py --left-hand`: 왼손은 이 옵션이 있을 때만 연다(포트/ID 미확인). 없으면 왼손 명령은 저장만 되고 촉각은 False.
- 실제 실행이 끝나면(성공·실패 모두) 바로 팔 제어를 놓지 않는다(놓으면 팔이 보행 제어기 기본 자세로 휘둘려 쟁반·캔을 칠 수 있다). 쟁반을 들고 있으면 사람이 받친 뒤 Enter, 아니면 `safe_retract()`(손 펴기 → 양손 0.95 m 이상으로 수직 상승 → 양손 준비 자세 → 시작 자세) 뒤에 놓는다.
- `close()`가 왼손 연결도 닫는다.

### 4.8 잡는 위치와 놓을 때 기울기 보정 (12-17, 서버 B)
- **잡는 위치**(`OFFSET_YZ`, 높이 −2/0/+2 cm × 손가락 방향 0–3 cm, 물체 3종, `results/handle_grasp_offset_sweep.json`): 지금 값 (0, 0.02)이 이미 가장 좋다. 0이면 손가락이 물체를 쳐서 넘어뜨리고, 3 cm면 더 기운다. 바꾸지 않았다.
- **놓을 때 물체를 떨어뜨리던 버그**: 쟁반 중앙(몸 왼쪽)에 오른손으로 내려놓는 자세가 허리 숙이기 한계 0.35 rad에서 2–3 cm 닿지 않았다. 4.4의 `PLACE_MAX_SCORE` 0.03 완화가 이것을 통과시켰고, `lower_until_contact`는 팔이 닿지 않아 생긴 지연을 접촉으로 보고 1.5–4.5 cm 위에서 놓았다(공칭 캔도 16 mm 위에서 떨어뜨려 운 좋게 섰던 것).
  - `WAIST_PITCH_MAX` 0.5 rad(손잡이 쟁반; 평판은 0.35). G1 한계 ~0.52. **실기: 서서 29° 숙임, 균형이 나쁘면 낮춘다**(낮추면 쟁반 중앙에 놓지 못하는 배치가 늘어난다).
  - `plan_place`: 놓는 자세와 1 cm 아래가 IK 6 mm 안에 닿아야 한다(`PLACE_MAX_EP`). 점수 기준은 0.02로 되돌렸다.
  - `move_palm_guarded`(시뮬레이션·실기): 목표가 팔 밖이면 접촉이 아니라 `guard_stop="reach"`로 멈춘다 → 프로그램은 "did not feel the tray"로 실패한다(떨어뜨리지 않는다).
- **기울기 보정**: 넘어지는 각도 `atan(r / 높이 절반)` − 6°를 기준으로
  - `plan_place`가 남는 기울기가 그 안인 후보(보정 비율 0–1, 7단계)를 먼저 고른다.
  - `approach_place` 안 `_upright_held`: 놓기 8 cm 위에서 물체 축을 재고(카메라, 안 보이면 측정 관절값 + 손 안 자세) 물체 중심을 축으로 손목을 돌려 3° 안으로, 최대 3회. 돌린 자세로도 놓는 높이 + 1 cm까지 닿는 만큼만 돌린다.
  - `inspect_held`는 손 안 자세를 측정 관절값의 손바닥 기준으로 저장한다(명령 기준이면 손목 처짐만큼 ~10° 틀렸다).
- 결과: 크기 20종(`results/handle_object_size_sweep_v2.json`) 성공 3 → 7(r 2.8·12 cm ×2, r 3.2·12 cm ×2, r 3.8·12 cm·450 g, r 4.4·20 cm·450 g). seed 100 `success_clean` 3 → 4/12, 공칭 성공(캔 0.1°, 쟁반 0.79°).
- 남은 실패: 20 cm 물체 다수(팔이 닿는 만큼만 돌려서 기울기가 남음, 쟁반 들 때 넘어짐), 가벼운(150 g) 큰 물체는 손 안 기울기 30–50° → 다시 잡으려 내려놓다 넘어뜨림, r ≥ 4.4 cm는 확인 단계에서 태그를 자주 못 본다. 손 안 미끄러짐 자체(잡는 힘)는 그대로다.

## 5. 다음에 할 일 (우선순위)
1. **잡기 품질(이제 가장 큰 원인)**: 손 안 기울기 23–29°, 오프셋 ~25 mm가 매번 같다(`G.offset` 공칭 (18, 0, 20) mm, 실제 약 (28, 10–15, 0) mm, 손바닥 좌표). 이 때문에 쟁반이 공칭보다 멀면(x ≳ 0.43) 놓을 곳이 팔 밖이 된다(seed 200 ep 5: 모든 후보 IK 3–5 cm). 잡기 자세/손 모양(`grasp_config.py`, hand lab 스윕)으로 기울기를 줄이거나 최소한 `G.offset`을 실제값으로 맞춘다.
2. **쟁반 yaw/위치 대응(손잡이)**: 손잡이 IK 오차 2–6 cm, 막힘. 허리 yaw를 더 쓰거나 몸 쪽으로 당겨 쥔다. 또는 평가 범위를 실제 놓일 범위로 정한다.
3. seed 100 ep 0, 6에서 들기까지 성공했는데 방해 물체 4번이 움직인 원인을 영상으로 확인한다(`run_cap.py --clutter --seed 100 --episodes 12`의 0, 6번 배치).
4. 캔이 실제 물체와 쟁반 사이에 끼인 배치(seed 100 ep 2, 10. ep 9는 75° 접근으로 성공)는 측면 잡기로는 불가능에 가깝다. 밀어서 빼내기, 또는 평가 배치에 최소 간격을 둔다.
5. 1–3 뒤 `--clutter --episodes 30` 이상으로 평가하고 영상 기록(`run_cap.py --clutter --seed N --video`).
6. 태그 위치가 시선 방향으로 약 1% 멀게 나온다(쟁반 태그 0.76 m에서 8.6 mm, 캔 0.61 m에서 4.4 mm, 수직 성분 0.4 mm). 쟁반 높이가 7–9 mm 낮게 추정된다. 원인(코너 위치 관례 등) 미확인.
7. LLM 시스템 프롬프트 `prompts/cap_system.md`에 새 API(장애물, 손잡이, 확인 단계)를 아직 적지 않았다. 생성 백엔드를 쓸 때 필요하다.
8. 동료 브랜치 `cap-real-depth-walk`를 확인해 합친다.
9. 실기:
   - `real_robot.py`에 양팔(`ik_dual`, `move_palms`, `set_hands`), 깊이 스트림(`camera_frame(depth=True)`, rs.align), 계획 장면 위임을 넣었다. 하드웨어에서는 돌려보지 않았다.
   - 왼손 Revo2 어댑터는 오른손처럼 SDK 호출이 VERIFY 표시로 남아 있다.

## 6. 알아둘 사실 (이번에 찾은 것)
- **배치**: 쟁반이 470 mm로 넓어서 캔은 쟁반 오른쪽 옆(0.40, −0.22), 쟁반은 (0.41, 0.08)에 둔다(`task_config.py`).
  - 오른팔은 y < −0.28의 캔에 닿지 않는다.
  - 캔을 놓을 수 있는 범위는 x ≲ 0.44다.
  - 쟁반을 x 0.47로 밀면 놓을 곳이 없고, x 0.36으로 당기면 손목이 테두리에 걸린다.
- **허리**: 손잡이 쟁반에서는 IK 허리 비용이 2배, yaw 한계가 ±0.6 rad다(`IK_WAIST_W`, `WAIST_YAW_LIM`). 평판 쟁반은 이전 값(10배, ±0.5)이다.
- **캔 접근 각도**: 45°로 잡으면 손 안에서 43° 기울고, 60°면 14°다.
- **경로 의존성**: 같은 목표 손 자세라도 경로에 따라 팔(허리 + 7관절) 자세가 달라진다. 그래서 충돌 검사는 실제로 갈 관절 자세로 해야 한다.
- **놓은 뒤 빠지기**: 손잡이 쟁반에서는 옆 7 cm 대신 2 cm만 비키고 위로 빠진다. 두 번째 2 cm 하강도 뺐다. 손목이 뒤쪽 테두리를 건다.
- **`go_home`**: 손잡이 쟁반에서는 먼저 0.95 m로 올렸다가 수평으로 뺀다.
- **손잡이 쥐기**: 바깥 10 cm에서 내려오면 팔이 닿지 않아 7 cm로 바꿨다.
  - 쟁반 무게중심이 손잡이보다 7.5 cm 앞이라 들면 앞으로 숙여지고, 팔도 처진다. 그래서 들기와 이동은 폐루프다.
- **머리 카메라 사각**: 카메라가 몸통에 고정되어 있다. 오른팔이 쟁반 옆 캔에 닿으려면 몸통을 왼쪽으로 돌리고 앞으로 숙여야 해서, 마지막 약 10 cm에는 캔이 화면 밖이다.
  - 격자 확인 결과 잡는 순간까지 보이는 캔 위치는 정면 중앙뿐이다.
  - 끝까지 보며 보정하려면 오른손 손목 카메라가 필요하다(하드웨어 변경).
- **디버그 방법**:
  - `api.debug_place = True`면 `plan_place`가 후보별 점수와 간격을 출력한다.
  - 재현 스크립트 예: `run_cap.sample_clutter_layout(np.random.default_rng(seed))`로 배치를 만들고 `build_scene.build(..., clutter=...)`로 장면을 만든다. 그다음 프로그램을 `place = plan_place` 앞까지 `cap.execute`로 실행하고, 그 뒤를 직접 호출한다.
- 장면 변경 뒤에는 `cap_pnp/assets/scene.xml`을 지워야 다시 생성된다(run_cap 에피소드는 매번 새로 만든다).

## 7. 이 브랜치에서 바뀐 파일
- 수정:
  - `cap_pnp/`의 `api.py`, `robot.py`, `build_scene.py`, `perception.py`, `task_config.py`, `grasp_config.py`, `run_cap.py`, `cap.py`, `real_robot.py`
  - `deploy/real_world/README.md`
- 추가:
  - `cap_pnp/programs/pick_can_place_tray_lift.py`
  - `cap_pnp/results/handle_*.json`
  - `cap_pnp/assets/tag_d{2..5}.png`(방해 태그)
  - `deploy/real_world/tag16h5_id0_40mm_can.pdf`, `tag16h5_id1_50mm_tray.pdf`
  - 이 문서
