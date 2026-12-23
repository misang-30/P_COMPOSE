# Hold Map

영상에서 홀드가 잘 보이는 기준 프레임을 선택하고 SAM 2 point prompt를 이용하여 홀드별 마스크, bbox, 중심 및 그룹 정보를 생성합니다.

- `holdMap_Frame_extractor.py`: 기준 프레임 저장
- `hold_multi_extractor.py`: 홀드 지정 및 마스크 추출
- `third_party/sam2/`: SAM 2 소스 및 모델 경로

설치: [통합 설치 가이드](../docs/INSTALLATION.md). 아래 명령은 저장소 루트에서 실행합니다. `climb.mp4`는 예시 영상 파일명입니다.

```bash
python 1_HoldMap/holdMap_Frame_extractor.py --input climb.mp4 --output output/climb/holdmap
python 1_HoldMap/hold_multi_extractor.py --image output/climb/holdmap/map_frame.png --output output/climb/holdmap
```

결과: `map_frame.png`, `hold_map.json`, `masks/` 등. 홀드 선택 조작은 [사용설명서](../docs/USER_GUIDE.md)를 참고합니다.
