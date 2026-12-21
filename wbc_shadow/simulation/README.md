# MuJoCo 인계 실험 소스

정지 상태 진단은 [상위 폴더](../README.md)에서 실행한다. 이 폴더는 [실험 결과](../results/README.md)에 사용한 시뮬레이션 쪽 구현을 보존한다. `loop.cpp`의 통신은 로컬 모의 토픽으로 제한되며 로봇 명령을 보내지 않는다.

이 코드는 기존 SteadyTray 실험 워크스페이스에서 `eval/load_test/wbc/runtime`에 해당한다. 공유 헤더 `qp.hpp`와 `estimate.hpp`는 이 저장소의 상위 폴더에 있다. 실험 환경에서는 두 헤더를 runtime에 함께 둔다. 상위 WBC 모듈, CaP, 정책, 승인된 초기 파지, 로컬 CycloneDDS와 `eval/realtime/run.sh`가 필요하다. 입력 기록은 실험 환경의 `eval/field/wbc_shadow_live_1221` 경로를 사용한다.

- `trace_inputs.py`와 `sensing.hpp`는 실기 수신 간격과 정지 센서 변동을 재생한다.
- `loop.cpp`에서 인계 중 직전 발목 명령을 제약 최적화에 전달한다. 실제 구동기의 제어 코드는 변경하지 않는다.
- `posture/suite.sh`는 기존 방식과 골반 기준 보정을 비교하고 `posture/continuity.sh`는 발목 토크 변화 억제를 함께 적용한다.
- `posture/summary.py`는 실험 워크스페이스의 원본 로그를 집계한다. 브랜치에는 [배치별 CSV](../results/simulation.csv)와 [집계표](../results/aggregate.csv)가 있다.

브랜치 복제본에서 원본 기록은 저장소 루트의 logs/wbc_shadow_live_1221에 있다. 이 복제본에서 simulation/trace_inputs.py는 해당 경로를 사용한다. simulation/validation/test_validation.py는 저장소의 wbc_shadow에서 관측기를 가져온다. 별도 실험 워크스페이스에서는 해당 워크스페이스의 경로 설정을 유지한다. 물리 모델과 정책이 없어도 아래 재생 검사는 저장소 루트에서 실행할 수 있다. MuJoCo 3.2.6 및 SciPy가 필요하다.

```bash
bash wbc_shadow/build.sh
python wbc_shadow/simulation/validation/test_validation.py
```
