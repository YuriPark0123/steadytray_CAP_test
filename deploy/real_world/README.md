# SteadyTray 실물 G1 실험 키트

대상: Unitree G1 29-DoF (rev 1.0), 정책 `exported/policy_9999.pt` (distillation student, 컵 pose = pos 3 + quat 4).
MuJoCo 검증 결과: `sim2sim_eval/README.md` / HF `yrpark/steadytray-sim2sim-eval`.

## 이 폴더

| 파일 | 용도 |
|---|---|
| `tag16h5_id0_50mm.pdf` | 컵 윗면에 붙일 AprilTag (A4, 4장). 생성/검증: `make_tag_pdf.py` |
| `tag16h5_id0_40mm_can.pdf` | CaP용 **캔 뚜껑** 태그 (ID0, 40 mm). policy 실행 시 config `camera.tag_size: 0.04` |
| `tag16h5_id1_50mm_tray.pdf` | CaP용 **트레이** 태그 (ID1, 50 mm). 위치: `cap_pnp/task_config.py`의 `TRAY_TAG_OFFSET` |
| `print/tray_holder_{left,right}_mm.stl` | 트레이 거치대 3D 프린트용 (원본 STL은 **미터 단위**라 mm로 변환해 둠) |
| `setup_host.sh` | 노트북 환경 설치 (CMake 4 우회 포함) |
| `hil_mujoco_test.py` | 실물 배포 스크립트 `deploy_real.py`를 MuJoCo 가짜 로봇에 붙여 돌리는 테스트 |
| `../scripts/tag_bridge.py` | 카메라가 PC2(로봇 내부)에 있을 때 태그 pose를 UDP로 노트북에 전송 |

## 배포 코드 변경점 (원본 대비, 커밋 안 함)
- `deploy_real.py`
  - **A 버튼은 태그가 보일 때만 동작** (태그 없이 시작하면 MuJoCo에서 0.4 s 안에 컵 전복)
  - **태그를 `--max_detection_timeout`(기본 0.5 s) 이상 놓치면 보행 명령 0** (제자리 균형 유지). 끄려면 `--no_stop_on_tag_loss`
  - 5초마다 카메라 지연(촬영→pose) 출력, p95 > 75 ms면 경고
  - `--tag_source udp --tag_port 9870`: PC2 브리지에서 태그 수신
  - 정책 warm-up: 첫 추론이 ~110 ms 걸려 A 직후 로봇이 0.1 s 멈칫하던 문제 제거
- `apriltag_camera.py`: RealSense global time 활성화 + 지연 통계 `get_latency_stats()`

## 준비물 체크리스트
- [ ] **거치대 2개 출력**: `print/*.stl`. 각 93×200×120 mm, 원본 부피 301 cm³. 학습 시 거치대 질량 0.05–0.3 kg → 한쪽 **0.3 kg 이하**(PLA/PETG infill 30–40% 정도, 출력 후 저울로 확인). 손목(손 장착 플랜지)에 고정 — 체결 구멍이 내 G1 플랜지와 맞는지 출력 전 슬라이서에서 확인
- [ ] **트레이**: 25.4 × 35.2 cm, 두께 ~1.8 cm, 0.3–0.7 kg, 미끄럼 적은 표면 (학습 마찰 1.2–2.0 → 고무 매트 등)
- [ ] **컵**: 원통, 지름 4.2–9 cm, 높이 7.5–20 cm, 0.05–1 kg. **윗면이 평평해야 함**(뚜껑/덮개) — 태그+여백 67 mm가 들어가야 함 → 지름 7 cm 이상 권장
- [ ] **AprilTag**: PDF를 **100% / 실제 크기**로 인쇄 → 100 mm 눈금 확인 → 검은 사각형 50 mm 확인(다르면 config `camera.tag_size`를 실측값으로). 회색 선대로 오려 컵 윗면 중앙에 평평하게. **방향은 상관없음**(학습 시 컵 yaw ±180° 랜덤)
- [ ] **카메라**: 학습 기준 = G1 머리 내장 D435i (`d435_link`, Unitree 공식 URDF와 동일 위치). 별도 카메라 장착 불필요
- [ ] 노트북 + 유선 LAN, 갠트리/호이스트, 리모컨

## 카메라 연결: 둘 중 하나
머리 D435i는 보통 로봇 내부 PC2(192.168.123.164)에 USB로 연결돼 있음.

**A. PC2에서 태그 인식 → 노트북으로 전송 (기본 권장)**
```bash
# PC2 (ssh unitree@192.168.123.164): 레포 복사 후
pip install numpy scipy pyyaml opencv-python pyrealsense2   # aarch64 휠이 없으면 Unitree 이미지의 librealsense 사용
CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install apriltag
python deploy/scripts/apriltag_camera.py --config deploy/configs/g1_29dof_walk.yaml   # 인식/지연 확인
python deploy/scripts/tag_bridge.py serve --host_ip 192.168.123.99 --port 9870
# 노트북: 수신 확인
python deploy/scripts/tag_bridge.py listen --port 9870
```
**B. 노트북에 D435를 USB3로 직접 연결** — README 원문 구성. 이 경우 카메라가 `d435_link`와 **같은 위치·각도**(torso 기준 (0.058, 0.018, 0.430) m, 아래로 47.6°)여야 함 — 사실상 머리 카메라 케이블을 노트북으로 연결하는 것 외엔 맞추기 어려움.

## 실행 순서
0. 노트북: `bash deploy/real_world/setup_host.sh`, LAN 고정 IP `192.168.123.99/24`, `ping 192.168.123.161`
1. **태그/지연 확인** (로봇 서 있는 자세에서 트레이에 컵 올리고)
   - `Target detected: True` 가 안정적으로 나오는지
   - `Latency capture->pose` p95가 **60 ms 이하 이상적, 75 ms 넘으면 중단** (학습 0–60 ms, MuJoCo에서 100 ms부터 전부 실패)
2. 로봇을 갠트리에 매단 채 전원 → zero torque 대기 → 리모컨 **L2+R2** (디버그 모드)
3. 실행
   ```bash
   python deploy/deploy_real/deploy_real.py --net <IFACE> --policy exported/policy_9999.pt \
       --config deploy/configs/g1_29dof_walk.yaml --tag_source udp --tag_port 9870   # B 방식이면 --tag_source 생략
   ```
4. **start** → 2초간 기본자세 → 트레이+컵을 거치대에 올림 → 갠트리를 내려 발이 닿게 (줄은 느슨하게 유지)
5. 태그 보이는지 확인 후 **A** (안 보이면 "A ignored" 출력)
6. 단계적으로:
   1) 빈 트레이로 제자리 → 2) 빈 컵 제자리 → 3) 빈 컵 짧게 전진 → 4) 물 조금 → 5) 회전/측면
   - 조이스틱은 on/off 방식: 기울이면 바로 최대 속도 (전진 0.5, 후진 0.3, 측면 0.4 m/s, 회전 0.4 rad/s)
   - 처음엔 config `vel_x_cmd: [-0.15, 0.25]` 처럼 낮춰서 시작 권장
7. 종료: **select** (즉시 damping) 또는 Ctrl+C

## 주의
- select는 항상 손에 — 관절 한계 초과 시 자동 damping 후 종료됨(`--soft_limit_factor 1.7`)
- 태그 가림(손, 조명 반사) 시 0.5 s 후 보행 정지. 반짝이지 않는 종이(무광) 사용 권장
- 첫 실행 전 `python deploy/real_world/hil_mujoco_test.py`로 코드 경로 점검 가능 (MuJoCo만 필요)
