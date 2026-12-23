# Learned Hold Contact Estimation

SAM 2 홀드 마스크와 SAM 3D Body 관절 좌표를 이용하여 손발-홀드 접촉 구간을 추정하는 모듈입니다. 

저장소 루트에서 실행합니다. `climb`은 이미 분석한 영상의 파일명 예시입니다.

```bash
python 2_Hold_Usage/_2_Learned/learned_contact.py --input output/climb
```

입력: `metadata.json`, `coordinates/frame_*.csv`, `holdmap/hold_map.json`, `holdmap/masks/*.png`.

출력: `hold_usage/hold_usage_prediction_learned.json` (`events[]`, `frames[]`, 모델 정보 및 자세 추정 stride). 프레임별 자세가 없는 구간은 보간하여 판정합니다.

## 판정 방식

- 목–골반 길이로 거리 및 속도 정규화; 손목과 엄지발가락을 판정점으로 사용.
- 후보 반경 몸통 길이의 0.5배, 가까운 홀드 최대 2개, 앞뒤 ±1초 특징.
- 15개 특징을 이용한 HistGradientBoostingClassifier 분류.
- 평활 0.2초, 진입 0.4 / 이탈 0.15, gap 1.0초, 최소 유지 0.8초 및 같은 손발의 겹침 정리.

모델은 scikit-learn 1.9.1에서 학습했습니다. 평가가 끝난 뒤 전체 데이터로 다시 학습한 배포 모델 자체의 독립 성능은 측정하지 않았습니다. 기존 연구 평가의 정답 홀드 마스크 및 매 프레임 자세 조건과 앱 기본 조건(사용자 클릭 마스크, stride 6)은 다릅니다. 짧은 접촉을 놓칠 수 있습니다.

[설치](../../docs/INSTALLATION.md) · [알고리즘](../../docs/ALGORITHM.md)
