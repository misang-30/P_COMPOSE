# Climber Tracking

사용자가 첫 클라이머 bbox를 지정하면 SAM 2가 클라이머를 추적합니다. 마스크에서 프레임별 bbox를 추출하여 SAM 3D Body에 전달하므로 자세 추정 단계에서 별도 사람 검출기를 실행하지 않습니다.

현재 앱 기본값: chunk 400, frame step 1. 저장소 루트에서 실행하는 예시입니다.

```bash
python 5_Climber_Detector/sam2_person_tracker.py --video climb.mp4 --output output/climb --chunk-size 400 --frame-step 1
```

출력: `output/climb/climberBBox/climb_bbox.json` 및 디버그 이미지. SAM 2 모델은 `1_HoldMap/third_party/sam2/`를 사용합니다.

[설치 가이드](../docs/INSTALLATION.md) · [사용설명서](../docs/USER_GUIDE.md)
