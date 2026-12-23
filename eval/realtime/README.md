# G1 전신 보행 시뮬레이션 환경

[현재 실험과 재생 방법](../pedestal/README.md) · [인계와 모니터](../pedestal/adaptive/FEEDBACK.md)

이 디렉터리는 CaP와 트레이 운반 실험에 쓰는 전신 보행 모형과 공통 실행기를 제공한다. 기존 보행 데모와 기록은 [이전 버전](https://github.com/YuriPark0123/steadytray_CAP_test/tree/6994fe1efb02afb9283613a48413ee09c0c987c7/eval/realtime)에서 확인할 수 있다.

저장소 루트에서 실행한다. [CaP 환경](../../cap_pnp/README.md)의 Python 3.11, MuJoCo 3.2.6, PyTorch, NumPy, SciPy, OpenCV, apriltag와 Unitree SDK2 Python 및 Cyclone DDS가 필요하다. SDK는 명령 직렬화와 CRC 검사에만 쓴다. 영상 제작에는 Pillow, imageio, imageio-ffmpeg와 Ubuntu의 Noto CJK 및 DejaVu 폰트가 필요하다. 실행기는 환경의 python 또는 CAP_SIM_PYTHON을 사용한다.

```bash
git lfs pull
bash eval/realtime/run.sh eval/realtime/test_gait.py
bash eval/realtime/run.sh -m unittest test_bridge_contract test_policy_orchestrator test_grasp_monitor test_grasp_feedback
```
