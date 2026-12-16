# SteadyTray sim2sim (MuJoCo) 검증 결과 — 2026-12-03

- 정책: `exported/policy_9999.pt` (distillation student, encoder 입력 103 = proprio 96 + 컵 pos 3 + quat 4)
- 환경: conda `g1_deploy` (python 3.11, mujoco 3.2.6, torch 2.7.0 CPU), 헤드리스(EGL)
- 스크립트: `eval_mujoco.py` — 원본 `deploy/deploy_mujoco/deploy_mujoco.py`의 제어 루프(50 Hz 정책, 500 Hz PD) 그대로, 뷰어 대신 지표/영상 기록
- 시나리오(각 20 s): stand / fwd 0.5 / back 0.3 / side 0.3 / yaw 0.4 / mixed(정지→전진→회전보행→후진→측면+회전→정지)
- 실패 판정: 골반 높이 < 0.45 m, 컵 기울기 > 45°, 컵이 트레이 밖, 트레이 낙하

## 결과

| 조건 | 결과 (6 시나리오) | 컵 기울기 평균 |
|---|---|---|
| 정답 관측 (원본 sim2sim과 동일) | **6/6 성공** | 3.3–3.8° (트레이 기울기와 거의 동일) |
| 컵 관측 = 0 (ablation) | 0/6, 0.4 s 내 전복 | — |
| 카메라 현실 조건: 30 Hz, 지연 50 ms, 노이즈 3 mm / 2° (warm start) | **6/6 성공** | 2.6–3.7° |
| 위 + 컵 질량 0.8 kg | 6/6 성공 | 1.0–1.5° |
| 15 Hz 갱신 / 위치 노이즈 10 mm / 회전 노이즈 5° (각각 단독) | 3/3 성공 | 3.0–5.9° |
| 지연 75 ms | 3/3 성공 | 3.6–3.9° |
| 지연 100 / 150 / 200 ms | **0/3** (0.7–17 s 내 전복) | — |

전진 0.5 m/s 명령에 20 s 동안 9.9 m 이동(추종 양호). 후진/측면은 명령 0.3 m/s 대비 실제 약 0.14–0.17 m/s.
정책 추론 CPU 1 ms 수준 (20 ms 제어 주기 대비 여유 충분).

## 실물 배포에 주는 시사점
1. **카메라 → 정책까지 지연이 핵심 위험.** 약 75 ms까지는 견디고, 100 ms부터는 실패. D435 30 fps(프레임 간격 33 ms) + USB + AprilTag 검출이면 50–80 ms 수준이라 여유가 크지 않음 → 실물 전 실제 지연 측정 권장.
2. **컵 관측이 0이면 즉시 전복.** `deploy_real.py`는 A 버튼 누를 때 태그 인식 여부를 확인하지 않고, 검출기의 초기 pose는 0 → 반드시 `apriltag_camera.py` 출력/`Target detected: True` 확인 후 A.
3. 노이즈, 15 Hz 갱신, 컵 질량 변화에는 강건함.

## 재현
```bash
cd /workspace/SteadyTray
MUJOCO_GL=egl /root/miniconda3/envs/g1_deploy/bin/python -I sim2sim_eval/eval_mujoco.py --out /tmp/out --video mixed \
  --warm_start --obs_hz 30 --obs_delay 0.05 --pos_noise 0.003 --rot_noise_deg 2
```
화면이 있는 PC에서는 원본 뷰어: `python deploy/deploy_mujoco/deploy_mujoco.py --policy exported/policy_9999.pt --config deploy/configs/g1_29dof_walk.yaml`
