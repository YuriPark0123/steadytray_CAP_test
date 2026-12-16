# 인수인계: G1 + Revo2 작업 재개 노트 (2026-12-16 기준)

이 저장소는 원본 SteadyTray(github.com/AllenHuangGit/SteadyTray)에 우리 작업을 더한 임시 백업이다.
원본 위에 얹은 변경은 아래 "추가·수정한 것"에 전부 적었다.

## 1. 지금 어디까지 왔나
| 단계 | 상태 | 문서 |
|---|---|---|
| SteadyTray sim2sim(MuJoCo) 검증, G1 29-DoF | 완료 (12-03) | `sim2sim_eval/README.md` |
| 트레이 거치 방식 비교(홀더 vs Revo2) | 완료 (12-04). 엄지 근위 마디 충돌 누락 있음, 아래 4 참고 | `sim2sim_eval/tray_mount/README.md` |
| 액체 위 떠 있는 태그(slosh) 연구 | 완료 (12-08) | `sim2sim_eval/slosh/` |
| 실기 키트(태그 PDF, 홀더 STL, HIL 테스트, tag_bridge) | 준비됨, 실기 미실행 | `deploy/real_world/README.md` |
| **CaP pick and place(캔 → 트레이), Revo2 측면 잡기** | **sim 검증 완료, 실기 미실행** | `cap_pnp/README.md` |
| 손잡이 트레이 + finetune 정책으로 걷기 | 손잡이 CAD 있음(기둥형, MuJoCo 접촉 검증), finetune 학습 중 | `handle/README.md` |
| **손잡이 쟁반 CaP(캔 올리기 → 양손으로 들기) + 배치·방해물 일반화** | **작업 중 (12-17 중단). 공칭 1회 성공, 방해물 무작위 1/12** | **`HANDOFF_PHASE_B.md`** |

CaP sim 최종 결과(`cap_pnp/results/final_*.json`): 공칭 29/30, 47/50 · 질량·마찰·노이즈 무작위화 47/50 ·
200~350 g 26/30 · 프롬프트만 받은 별도 LLM이 쓴 프로그램은 공칭 30/30, 무작위화 41/50.
영상은 `cap_pnp/videos/`, 요약 페이지는 `cap_pnp/report/index.html`(브라우저로 열면 된다).

## 2. 새 서버에서 시작하기
```bash
git clone <이 저장소> SteadyTray && cd SteadyTray
conda env create -f cap_pnp/environment_g1_deploy.yml   # sim 환경(이름 g1_deploy, CPU torch)
conda activate g1_deploy; export MUJOCO_GL=egl            # 화면 있으면 glfw도 된다
python cap_pnp/run_cap.py --video demo.mp4                 # scene.xml은 처음 실행 때 자동 생성
python cap_pnp/run_cap.py --episodes 30 --seed 0           # 29/30이 나오면 환경 재현 OK
```
- 실기 PC에는 sim 환경 외에 `unitree_sdk2py`, `pyrealsense2`, BrainCo SDK가 더 필요하다(이 yml에는 없음).
- `deploy/deploy_real/environment.yml`은 원본 SteadyTray 실기 정책용 환경이다.

## 3. 실기 CaP 실험 전에 해야 할 것 (순서대로)
1. **정할 것**:
   - Revo2가 어느 PC에 어떻게 연결되는지(USB-RS485/CAN 등)와 SDK 이름·버전
   - 코드를 로봇 PC2에서 돌릴지, 노트북에서 돌릴지. 머리 D435i는 PC2에 연결돼 있을 가능성이 높다. 노트북에서 돌리면 `deploy/scripts/tag_bridge.py` 방식으로 카메라 영상이나 태그 결과를 받아야 한다.
   - 서 있는 loco 모드에서 `rt/arm_sdk` 상체 제어를 같이 쓸 수 있는지
2. **코드 채우기**:
   - `cap_pnp/real_robot.py`의 `Revo2Adapter` 세 함수(위치 명령, 위치 읽기, Touch 센서). 지금은 `NotImplementedError`이거나, SDK가 없으면 명령을 출력만 한다.
   - 카메라를 원격으로 받는다면 `camera_frame()`
3. **단계별 시험**(각 단계를 통과해야 다음으로):
   1. 인식만: 카메라로 잰 좌표를 줄자 값과 비교하고, 2 cm 넘게 틀리면 카메라 외부 파라미터를 보정한다.
   2. 손만: pre_grasp → wrap → squeeze → 놓기를 돌려 각도 단위, 쥐는 힘, 장착 방향을 확인한다.
   3. `python cap_pnp/run_real.py --iface <if> --dry-run`으로 모터 명령 없이 계획과 IK를 출력한다.
   4. 팔만: 서 있는 모드에서 속도 0, 비상정지를 쥐고, 가능하면 hoist에 매단다. 낮은 게인으로 ready 자세까지만 움직이고 허리 앞숙임 때 균형을 확인한다.
   5. 허공 접근: 캔 5 cm 앞까지만 간다.
   6. 잡고 2 cm 들기 → 전체 과제.
4. **실물 사양**(`cap_pnp/task_config.py`와 일치시켜야 함):
   - 캔: Ø64 × 120 mm, 80~200 g, 뚜껑에 tag16h5 ID0 40 mm
   - 트레이: 254 × 352 × 16 mm, 중심에서 (+85 mm 앞, +125 mm 왼쪽)에 ID1 50 mm, 인쇄된 태그 위쪽이 로봇에서 먼 쪽
   - 책상: 높이 0.70 m, 앞 모서리는 골반에서 0.24 m
   - 배치: 캔과 트레이는 `cap_pnp/results/reach_map.png`의 초록 영역 안
   - 태그 인쇄: `python deploy/real_world/make_tag_pdf.py --tag_id 0 --size_mm 40` (ID1은 `--tag_id 1 --size_mm 50`)

## 4. 앞 단계에서 얻은 것 중 계속 유효한 것
- **원본 SteadyTray 정책 실기 배포**:
  - 카메라 → 정책 지연은 75 ms까지 버티고 100 ms 이상이면 실패한다.
  - 컵 관측이 0이면 0.4 s 안에 넘어진다. 그래서 `deploy_real.py`를 고쳐 태그가 인식될 때만 A로 시작하고, 태그를 잃으면 속도 명령을 0으로 하며, 지연을 출력하고, UDP 태그 입력을 받고, warm-up을 하게 했다. 이 수정본이 이 저장소에 들어 있다.
- **트레이를 Revo2로 쥘 때**: 손바닥 위에 그냥 얹으면 stress 조건에서 실패한다(48%/31%). 손바닥 + 부드러운 고정(벨크로, 스트랩)은 100/100/80.7%로 홀더(85%)와 비슷하다. 영상과 표는 HF `yrpark/steadytray-sim2sim-eval`의 `tray_mount/`에 있다.
- **Revo2 공식 URDF의 엄지 근위 마디**: 메시가 `*_visual_link` 하나뿐이다. 이것을 충돌에서 빼면 엄지가 물체를 통과한다. `cap_pnp`에서는 고쳤다. 하지만 `sim2sim_eval/eval_tray_mount.py`(12-04)는 이 메시를 뺀 상태로 돌린 결과이므로, 손잡이 단계에서 Revo2로 트레이를 쥐는 시뮬레이션을 할 때 같은 수정을 적용해야 한다.
- **slosh**: 맹물은 정책이 스스로 흔들림을 키운다. 점성 액체(ζ≈20%)는 2~3 s 안에 가라앉는다. 권장 용기는 Ø12.5 cm, 깊이 7 cm.

## 5. 외부에 있는 데이터
- HF `yrpark/steadytray-sim2sim-eval`(public): sim2sim, tray_mount, slosh 결과와 고해상도 영상, real_world 키트
- `sim2sim_eval/**/*.mp4`는 용량 때문에 git에서 뺐다(HF에 있음). `cap_pnp/videos/`의 영상 3개는 git에 포함했다.

## 6. 추가·수정한 것 (원본 대비)
- 수정: `deploy/deploy_real/deploy_real.py`, `deploy/scripts/apriltag_camera.py`(위 4의 안전 수정)
- 추가: `deploy/scripts/tag_bridge.py`, `deploy/real_world/`, `sim2sim_eval/`, `cap_pnp/`, `HANDOFF.md`
- `.gitignore`: 생성 XML(`_variant_*`, `_slosh_*`, `cap_pnp/assets/scene*.xml`)과 sim2sim 영상을 제외
