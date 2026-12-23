# 손잡이 없는 트레이 운반과 실시간 모니터

[실험 기록과 한계](adaptive/FEEDBACK.md) · [정책 계약](bridge_design/CONTRACTS.md) · [영상 생성](adaptive/film/README.md) · [외란 비교 32회](adaptive/results/feedback/summary.json)

MuJoCo 전용이다. CaP가 물체를 트레이에 놓고 몸 위치를 맞춘다. 중심 오차와 불확실성의 합이 15 mm 이내여야 트레이 아래로 양팔을 넣는다. 인계 시점과 운반 중에는 지지력, 기울기, 중심 이탈과 상대 움직임 등을 20 ms마다 확인한다. 실제 로봇의 동작이나 실시간 마감은 검증하지 않았다.

- [물체 교체](adaptive/results/online/cap.json) 실험에서는 추론 중 RGB-D 관측이 두 번 연속 달라져 첫 요청을 취소했다. 형식이 잘못된 두 번째 응답을 거부하고 세 번째 응답의 양손 계획으로 배치 후 52.7 cm 후진했다.
- [엄지 제한](adaptive/results/opposition/cap.json) 실험에서는 오른손 엄지 회전 검사가 두 번 실패해 한 손 파지를 차단했다. 양손으로 바꿔 중심 오차 3.66 mm로 배치했다.
- [접촉 보정](adaptive/cooperate.py)과 [운반 보정](adaptive/transport.py)은 로컬 제어 루프에서 실행한다. 모델의 응답은 제한된 [동작 명세](adaptive/program.py)로 검사한다.

## 오프라인 검사

저장소 루트에서 실행한다. NumPy와 인접한 RoboBRIDGE-X 개발본이 필요하다. 해당 개발본에는 `src/robobridge_x/harness/orchestrator.py`, `src/robobridge_x/policies/notes.py`, `experiments/selection_study.py`가 있어야 한다. 이 별도 프로젝트의 소스는 포함하지 않았다. 아래 검사는 모델 호출이나 로봇 연결 없이 저장한 시뮬레이션 입력을 사용한다.

```bash
p=eval/pedestal
export PYTHONPATH="../RoboBRIDGE-X/src${PYTHONPATH:+:$PYTHONPATH}"
python3 -B -m unittest discover -s "$p/adaptive"
python3 -B -m unittest discover -s "$p/bridge_design"
python3 -B "$p/bridge_design/audit.py"
```

마지막 명령은 29개 시험에서 관측으로 계산한 계약 판정을 확정한 다음 정답과 비교하고 `bridge_design/report/index.html`을 만든다. [영상 생성](adaptive/film/README.md)에는 저장된 궤적과 Git LFS 태그 이미지, MuJoCo 렌더링 환경을 사용한다. 영상 파일은 별도로 생성한다.

## 물리 시뮬레이션 재생

[기존 G1 환경](../realtime/README.md)과 Git LFS로 받은 `exported/policy_9999.pt`, `cap_pnp/assets/tag_*.png`가 필요하다. 저장된 모델 결정을 재검사하며 같은 시간 동안 물리 시계를 진행한다. 모델을 다시 호출하지 않는다.

기립 자세와 관측 지연에는 같은 저장소에 있는 [기립 기록](https://github.com/YuriPark0123/steadytray_CAP_test/tree/f80ef4b753498166ffedbc05f4fe58e1be68682d/logs/wbc_shadow_live_1221)을 쓴다. 이미 파일이 있다면 해당 디렉터리를 `CAP_TRACE_DIR`로 지정한다. 없으면 별도 임시 폴더에 다음과 같이 추출한다. 현재 브랜치를 전환할 필요가 없다.

```bash
ref=f80ef4b753498166ffedbc05f4fe58e1be68682d
git fetch origin "$ref"
export CAP_TRACE_DIR=$(mktemp -d)
file=shadow_20261221_224741_pitch65.npz
git show "$ref:logs/wbc_shadow_live_1221/$file" > "$CAP_TRACE_DIR/$file"
```

```bash
a=eval/pedestal/adaptive
out=$(mktemp -d)
bash eval/realtime/run.sh "$a/run.py" upsize "$out/online" --replay "$a/results/online"
bash eval/realtime/run.sh "$a/run.py" stuck_thumb "$out/thumb" --replay "$a/results/opposition"
bash eval/realtime/run.sh "$a/feedback_sweep.py" "$out/paired"
```

`--replay`를 생략하면 모델을 새로 호출하므로 사용 가능한 로컬 Codex 환경과 모델 권한이 필요하다. 실험 수치와 임계값은 특정 모의 물체와 접촉 조건에서 얻은 개발용 결과다.
