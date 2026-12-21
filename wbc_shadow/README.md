# G1 정지 상태 읽기 전용 진단

[실험용 정지 WBC 인계와 무송신 점검](desk/FIELD.md)

[Jetson 책상 인계 오프라인 점검](desk/README.md) · [카메라 지연 시 내려놓기 영상](desk/desk_return.mp4)

독립 실행하는 `observe.py`는 저장 기록을 재생하거나 G1의 `rt/lowstate`를 구독한다. 모터 명령, 제어권 전환, 자세 변경, 손 제어, 카메라 제어 기능이 없다. 연결해도 로봇을 보호하거나 정지시키지 않는다. 출력의 `authorized`는 항상 거짓이다. 실기 코드가 가져오는 별도 검사 모듈 `guard.py`는 아래에 설명한다.

## Jetson에서 정지 기록 한 번 받기

이미 안정적으로 지지된 무부하 기립 상태에서만 사용한다. 기존 로봇 동작용 `run.sh`를 실행할 필요가 없다. 지난 두 기록과 같은 네트워크 인터페이스가 eth0인 경우 저장소 루트에서 아래 명령을 실행한다.

```bash
bash wbc_shadow/check_standing.sh eth0
```

수신 10초 후 계산이 끝나면 `NPZ` 뒤에 저장 경로가 표시된다. 홈 폴더의 `shadow_날짜_시각_pitch65.npz` 한 개로 보정 전후를 재생할 수 있다. 품질 경고가 있어도 파일을 보존한다. 파일이 없으면 콘솔 오류를 기록한다. 이 명령은 아래의 일반 실행기에 `--pitch-fraction 0.65`를 전달한다. 실제 로봇 제어, 트레이 운반, 보행 중 보호 기능은 포함하지 않는다.

[실기 기록과 시뮬레이션 결과](results/README.md) · [발목 비교 그래프](results/ankles.png)

## 기립 자세 보정 실험

기본값은 기존 0° 기준이다. `--pitch-fraction 0.65`를 추가하면 양발 지지를 처음 확인했을 때 골반의 앞뒤 기울기 중 65%를 최대 ±2° 범위에서 자세 목표로 보존한다. 지지 조건이 깨지면 다음 지지 시점에 다시 초기화한다. 동일한 정지 기록에서 두 설정의 `ankle_abs_difference_median_Nm`과 `ankle_abs_difference_peak_Nm`을 함께 비교한다. 두 값은 가상 토크와 모터 추정 토크 사이의 절대 차이로 좌우 순서다. 이 도구는 모터 명령을 보내지 않는다.

## 오프라인 확인

저장소 루트에서 실행한다. Linux, g++ C++17, Python, NumPy, MuJoCo 3.2.6이 필요하다. SDK는 실시간 수신과 모의 구독 테스트에만 필요하다. `model.xml`은 관절 동역학만 보존한 모델로, 로봇 제어나 충돌 검사에 사용하지 않는다. 이 패키지에 포함된 설정과 모델을 함께 사용한다.

```bash
bash wbc_shadow/run_shadow.sh --replay logs/1221_195216/steady_transition.npz --out logs/check.npz
```

재생 기록에서는 전환 시작 후 1.512초에 골반 변위 경고가 발생하고 1.809초에 처음으로 양발 지지 여부가 불확실해진다. 기록에 있는 실측 상태를 입력한 진단이다. 당시의 미송신 명령을 로봇에 보내지 않는다.

## 수동 수신

현장에서 이미 안정적으로 지지된 무부하 정지 상태의 데이터를 읽는 용도다. 새 동작이나 실험을 시작할 필요가 없다. 로봇 SDK가 설치된 수신 컴퓨터에서 실제 네트워크 인터페이스 이름을 환경변수 `G1_INTERFACE`로 지정한 경우만 다음 형태로 구독할 수 있다. `--interface` 없이 네트워크에 접속하지 않는다.

```bash
bash wbc_shadow/run_shadow.sh --interface "${G1_INTERFACE:?}" --seconds 10 --out logs/stationary.npz
```

수신 모드는 Unitree SDK2 Python의 G1 HG 형식, PR 모드와 29자유도 기종 번호 2 또는 5를 검사한다. 같은 tick에서 CRC가 달라진 메시지는 별도 표본으로 수신한다. CRC 오류, 역순 tick과 동일 tick·CRC 반복, 모터 상태 플래그, 비정상 입력을 기록한다. 수신이 없으면 결과를 생성하지 않는다. 관측 계산은 수신 종료 후 수행한다. 고유 tick 비율 95% 미만, 4 ms 초과 간격, 불충분한 녹화 시간, 추정 실패, 지지 또는 변위 경고가 있으면 파일을 보존하고 비정상 종료한다. 수신 PC의 단조 시각 기준이므로 네트워크 단방향 지연을 측정하지 않는다. 기존 파일은 덮어쓰지 않는다.

`q, dq, tau_est, quat, gyro`는 관절각·속도·추정 토크와 쿼터니언(wxyz)·각속도다. `foot_N`은 준정적 수직력 추정치이며 부호를 보존한다. 음수는 접촉이나 동역학 가정이 깨질 수 있다는 진단 신호다. `relative_base`는 양 발목 중점 기준 골반 위치(m)다. 최초 대비 전후 40 mm 또는 좌우 35 mm를 넘으면 `drift_alarm`을 유지한다. `projection`은 측정 토크를 기준으로 정지 제약을 적용한 29개 가상 토크(Nm)다. 실제 정책 출력이나 송신 기록으로 해석할 수 없다. 기본값은 무부하이며, 오프라인 `--loaded`는 전체 하중 1.342 kg을 가정한다. 정지 자세의 순간별 계산이므로 500 Hz 제어가 재현되지는 않는다. `status`가 0이 아닌 시점의 가상 토크는 NaN이다. 각 상태의 개수는 `summary`에 저장된다.


## 설치 환경과 테스트

`run_shadow.sh`는 `~/miniforge3/envs/g1_deploy_real/bin/python`이 있으면 사용하고, 없으면 PATH의 `python`을 사용한다. 다른 환경은 `SHADOW_PYTHON`으로 지정할 수 있다. 실행할 때 로컬에서 관측 모듈을 빌드한다. 빌드 후 같은 환경에서 `python wbc_shadow/test_shadow.py`를 실행한다. 테스트는 저장된 기록과 모의 구독기를 사용한다.

## 수신 처리와 전환 기록 분석

기본 수신 모드 `--reader deferred`는 네 개까지 보관하는 DDS 큐와 재사용하는 대기 객체로 직렬화된 표본을 수신하고 단조 시각을 기록한다. 기록 종료 후 SDK 형식으로 해석하고 CRC 및 상태를 검증한다. 수신 후 처리가 끝날 때까지 기다린 시간은 수신 간격에 포함하지 않는다. 기록 용도로만 사용한다. 설치한 CycloneDDS의 내부 함수 `ddspy_take`를 가져올 수 없으면 기존 SDK 방식으로 시작한다. `--reader sdk`로 직접 지정할 수도 있다. `--reader persistent`는 같은 크기의 큐를 사용하고 즉시 역직렬화한다. `summary.reader`에 사용한 방식이 남는다. `tick_skew_span_ms`는 수신 시각과 로봇 tick 사이의 상대 시차 변동 폭이다. 시계 오차와 드리프트가 포함된다. 품질 판정 기준을 완화하지 않았다.

`transition.py`는 빌드된 진단기와 기존 `steady_transition.npz`의 송신 명령 열로부터 예상 PD 토크를 계산해 가상 WBC 결과와 비교한다. 기록 경로 한 개를 인수로 받는다. 미송신 행, 잘못된 입력, 지지 또는 변위 경고에서 비교를 중단한다. 실제 제어 신호를 보내지 않는다.

[실기 기록 세 건 및 인계 시험 결과](simulation/validation/README.md)

[보행 중 정책 지연과 발목 토크 여유 시험](simulation/recovery/README.md)


## 책상 인계 검사

[실기 경로와 중단 처리](../ST_FROM_GRASP_STOPS.md#WBC-검사-적용-범위) · [실기 로그 재생 결과](guard_replay.json) · [추가 모의 시험 57건](simulation/recovery/field_check.csv)

다음 명령은 저장소 루트에서 MuJoCo 3.2.6이 설치된 같은 Python 환경으로 실행한다. SDK와 네트워크가 필요 없다.

```bash
SHADOW_PYTHON="$(command -v python)" bash wbc_shadow/build.sh
python -m wbc_shadow.check_handoff
```

저장된 준비 기록과 전환 기록을 따로 초기화해 검사한다. 1221_195216의 준비 기록 32개는 통과한다. 전환 기록은 40개 통과 후 1.1932초에 거부된다. 이때 양쪽 발목 중 큰 절댓값은 PD 명령 환산 4.45 Nm, WBC 예상 18.62 Nm, 재분배 계산 후 17.91 Nm다. 원안이 이미 한도를 넘었으므로 재분배안으로 승인을 대체하지 않는다. 당시 센서 수신 지연과 추론 대기시간은 복원할 수 없어 0으로 두고, 전환 로그에 없는 태그도 신선하다고 가정했다. 500 Hz 연속 제어의 증거로 사용할 수 없다.

실기 경로에 추가한 검사는 승인 또는 거부만 한다. 보정 토크 적용, 두 정책 동시 추론과 장애 시 감속은 별도 MuJoCo 실험에서만 사용했다. 실기에서 해제 후 감쇠는 균형 유지나 기존 기립 제어 복귀를 보장하지 않는다.

### 검증 범위

로컬 복사본에서 로봇에 설치된 절대 경로만 동일한 모델·설정 파일의 로컬 경로로 연결했다. 실기 SDK 통신과 모터 송신은 모의 객체로 대체했다.

- `test_guard`, `test_steady_handoff`, `test_grasp_handoff`, `test_steady_pose`, `test_realtime_tray`는 98건 통과했다. 정지 인계 중 기존 송신자 재등장, 응답 불명, 새 측정 없는 명령 변경과 지연도 포함한다. `test_shadow.py` 10건과 `simulation/validation/test_validation.py` 2건도 통과했다.
- 별도 `lower_outside` 경로에서 기존 후보가 모두 거부된 경우에만 손잡이 뒤 25 mm 진입 후보를 검사한다. 30 mm 몸통 간격 기준을 유지했다. 해당 장면에서 기존 6건 실패가 모두 해소됐다.
- `test_handle_entry`, `test_withdrawal`, `test_elbow_lift`, `test_lift`는 변경 전 f80ef4b와 변경 후 모두 119건 중 107건 통과했다. 기존 선행 들기 시험 11건은 시작 자세부터 오른손목과 몸통 간격이 26.61 mm여서 30 mm 기준을 충족하지 않는다. 병을 놓은 후 오른팔 회수 1건도 경로를 찾지 못했다. 이 두 경로는 책상 위 양손 파지 직후 인계와 별개로 미해결이다.
