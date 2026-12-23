# 분석 파이프라인 및 출력

| 단계 | 실행 코드 | 주요 역할 |
|---|---|---|
| Frame selection | `1_HoldMap/holdMap_Frame_extractor.py` | 홀드 맵 기준 프레임 저장 |
| Hold segmentation | `1_HoldMap/hold_multi_extractor.py` | 사용자 지정 홀드의 SAM 2 마스크 생성 |
| Climber tracking | `5_Climber_Detector/sam2_person_tracker.py` | 프레임별 클라이머 bbox 추적 (chunk 400, step 1) |
| Pose | `sam-3d-body-main/noDetect_video_demo.py` | 외부 bbox 기반 2D/3D 자세 및 메시, 기본 앱 stride 6 |
| Contact | `2_Hold_Usage/_2_Learned/learned_contact.py` | 후보 홀드 특징, GBDT 분류, 시간 후처리 |
| Motion | `3_Motion_Algorithm/` | 관절 각도 및 접촉 기반 지표 계산 |
| UI | `4_Dashboard_PyQt/dashboard_v1_5.py` | 분석 단계 실행 및 결과 동기화 |

## 접촉 추정
손목과 엄지발가락을 기준으로 주변 홀드를 탐색합니다. 거리, 상대 위치, 속도, 접근 방향, 후보 순위 등 15개 특징을 HistGradientBoostingClassifier에 입력하여 접촉 점수를 계산합니다. 이후 시간적 평활화, 진입·이탈 임계값, 짧은 공백 연결 및 최소 유지 시간 조건을 적용하여 접촉 구간을 생성합니다.

세부 설정과 모델 정보는 [접촉 판정 모듈](../2_Hold_Usage/_2_Learned/README.md)을 참고합니다.

## 결과 구조
```text
output/<video_stem>/
├── holdmap/
│   ├── map_frame.png
│   ├── hold_map.json
│   └── masks/
├── climberBBox/
│   └── <video_stem>_bbox.json
├── coordinates/
│   └── frame_*.csv
├── mesh_rgba/
│   └── frame_*.png
├── metadata.json
└── hold_usage/
    └── hold_usage_prediction_learned.json
```

관절 및 메시 정보는 단안 영상 기반 추정값이며, 접촉 기반 지지 지표는 실제 힘 센서 측정값이 아닙니다.
