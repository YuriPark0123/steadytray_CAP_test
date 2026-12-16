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
| 영상·결과(공개) | HF dataset `yrpark/steadytray-sim2sim-eval`: `cap_handle/`(손잡이 들기 성공 영상 + 기록 + README), `real_world/`(태그 PDF 포함 실기 키트) |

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
**현재 코드(이 브랜치) 공칭 배치 1회**: 성공(`program_ok`, `success_lift` 모두 true). 12-17에 두 서버에서 확인했다.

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
- 공칭 배치에서 `inspect_held()`가 캔을 보지 못한다(`seen: False`). 그래서 공칭 잡기 오프셋으로 진행한다.
  - 확인 자세 (0.42, −0.16, 0.93)에서 실제로는 태그가 안 보이는 경우가 있다는 뜻이다. 다음 작업에서 확인 자세나 시야 판정을 고쳐야 한다.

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
  - `inspect_held()`: 잡은 캔을 머리 카메라 앞(손바닥 (0.42, −0.16, 0.93))으로 가져와 손 안의 위치와 기울기를 재고 `held`에 저장한다. 프로그램은 기울기 20° 또는 어긋남 3 cm를 넘으면 내려놓고 다시 잡는다.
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

## 5. 다음에 할 일 (우선순위)
1. **잡기 접근 판정 진단**: ep 0, 5, 9–11을 `scratch` 스크립트로 재현한다(아래 6의 디버그 방법). 어느 검사(경로/자세/어느 형상)에서 막히는지 확인한 뒤 여유값을 조정하거나, 경로를 관절 보간 대신 "위로 들었다가 접근"으로 바꾼다.
2. **나쁜 잡기 처리**: 다시 잡을 때 다른 접근 각도나 위치 보정을 쓴다. 손 안 기울기를 줄이는 방향(`grasp_config.py`, 예전 hand lab 스윕 방식)도 검토한다.
3. **쟁반 yaw 대응**: 손잡이 쥐기에 허리 yaw를 더 쓰거나 몸 쪽으로 당겨 쥔다. 또는 평가 범위를 실제 놓일 범위로 정한다.
4. 공칭 배치에서 `inspect_held()`가 캔을 못 보는 문제(4.1)를 고친다. 1–3과 함께 공칭 배치를 다시 확인하고, `--clutter --episodes 30` 이상으로 평가한 뒤 영상 기록(`run_cap.py --clutter --seed N --video`).
5. LLM 시스템 프롬프트 `prompts/cap_system.md`에 새 API(장애물, 손잡이, 확인 단계)를 아직 적지 않았다. 생성 백엔드를 쓸 때 필요하다.
6. 동료 브랜치 `cap-real-depth-walk`를 확인해 합친다.
7. 실기:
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
