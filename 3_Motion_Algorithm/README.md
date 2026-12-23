# Motion Analysis

- `climbing_feedback_math/climbing_metrics.py`: 관절 각도(팔꿈치, 어깨, 무릎), 팔 뻗음 비율, 몸통 기울기 등 자세 지표.
- `physical_hold_usage/physical_hold_usage.py`: 접촉 정보 및 자세를 이용한 상대 지지율, 지지 구조, 안정성 관련 지표.

접촉 기반 지지율은 2D 정적 평형 및 최소 노름의 힘 배분 모델을 이용한 추정 지표이며 실제 힘 센서 측정값이 아닙니다. 지지 다각형은 2D 투영 기반으로 3D 물리적 안정성을 보장하지 않습니다.

[알고리즘 및 출력](../docs/ALGORITHM.md) · [사용설명서](../docs/USER_GUIDE.md)
