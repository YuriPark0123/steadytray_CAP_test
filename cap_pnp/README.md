# G1 + Revo2: Code-as-Policy pick and place (MuJoCo 검증) — 2026-12-16

과제: 책상 앞에 선 G1이 **오른손 BrainCo Revo2 Touch**로 책상 위 캔(뚜껑에 AprilTag)을 **옆에서 잡아**(위에서 잡기 금지)
책상 위 트레이에 세워 놓는다. 이후 단계(손잡이 달린 트레이를 쥐고 finetune된 SteadyTray 정책으로 걷기)의 준비 과정이다.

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
| `programs/pick_can_place_tray.py` | 기준 프로그램. 프롬프트에 적힌 API만 써서 오프라인으로 작성 |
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
- LLM을 실제로 호출하는 경로(`--backend anthropic`)는 서버에 API 키가 없어 실행하지 못했다. 대신 프롬프트만 받은 별도 LLM 인스턴스가 쓴 프로그램으로 프롬프트가 충분한지 검증했다.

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
