# COMPOSE

**Camera-based Climbing Motion and Hold Interaction Analysis**

COMPOSE는 단일 카메라로 촬영한 클라이밍 영상에서 클라이머의 자세와 홀드 접촉 구간을 추정하고, 동작 분석 결과를 시각화하는 프로그램입니다.

## 시연 영상

[![COMPOSE 실행 화면](assets/UI.png)](https://www.youtube.com/watch?v=h4O8Gq9Z01Q)

[YouTube에서 시연 영상 보기](https://www.youtube.com/watch?v=h4O8Gq9Z01Q)

## 주요 기능

- SAM 2 기반 홀드 마스크 생성 및 홀드 맵 구성
- SAM 2 기반 클라이머 추적 및 프레임별 Bounding Box 추출
- SAM 3D Body 기반 2D/3D 관절 좌표 및 인체 메시 추정
- GBDT 기반 손·발의 홀드 접촉 구간 추정
- 관절 각도, 몸통 기울기 및 접촉 기반 지지 지표 계산
- PyQt6 기반 영상, 분석 결과 및 접촉 타임라인 시각화

## 시스템 구성

```mermaid
flowchart TD
    A[클라이밍 영상] --> B[기준 프레임 선택]
    B --> C[SAM 2 홀드 분할]
    C --> D[Hold Map]
    A --> E[SAM 2 클라이머 추적]
    E --> F[프레임별 Bounding Box]
    F --> G[SAM 3D Body]
    G --> H[2D/3D 관절 좌표 및 인체 메시]
    D --> I[홀드 접촉 후보 및 특징 추출]
    H --> I
    I --> J[GBDT 및 시간적 후처리]
    J --> K[홀드 접촉 구간]
    H --> L[동작 분석]
    K --> L
    A --> M[PyQt6 Dashboard]
    D --> M
    H --> M
    K --> M
    L --> M
```

## 개발 환경

| 항목 | 버전 및 사양 |
|---|---|
| OS | Ubuntu 24.04 LTS |
| GPU | NVIDIA GeForce RTX 3060 12 GB |
| Python | 3.11.17 |
| PyTorch | 2.3.1+cu121 |
| torchvision | 0.18.1+cu121 |
| CUDA Toolkit | 12.1 |
| NVIDIA Driver | 580.178.04 |
| PyQt6 | 6.11.0 |
| scikit-learn | 1.9.1 |

## 설치 및 실행

[설치 가이드](docs/INSTALLATION.md)에 따라 Conda 환경을 생성하고 의존성 및 모델 가중치를 설치합니다. 설치가 끝나면 저장소 최상위 폴더에서 다음 명령을 실행합니다.

```bash
conda activate compose
python scripts/check_environment.py
python 4_Dashboard_PyQt/dashboard_v1_5.py
```

- [설치 가이드](docs/INSTALLATION.md)
- [사용설명서](docs/USER_GUIDE.md)
- [알고리즘 및 출력 데이터](docs/ALGORITHM.md)
- [오류 해결](docs/TROUBLESHOOTING.md)

## 소스 코드 구성

| 경로 | 기능 |
|---|---|
| [1_HoldMap](1_HoldMap/) | 기준 프레임 선택 및 홀드 분할 |
| [2_Hold_Usage/_2_Learned](2_Hold_Usage/_2_Learned/) | 손·발 접촉 추정 |
| [3_Motion_Algorithm](3_Motion_Algorithm/) | 관절 및 지지 지표 계산 |
| [4_Dashboard_PyQt](4_Dashboard_PyQt/) | GUI 및 분석 파이프라인 |
| [5_Climber_Detector](5_Climber_Detector/) | 클라이머 추적 |
| [sam-3d-body-main](sam-3d-body-main/) | 외부 Bounding Box 기반 자세 및 메시 추정 |
| `docs/` | 설치 및 기술 문서 |
| `scripts/` | 실행 환경 검사 |
| `assets/` | 실행 화면 |

## 사용 조건

고정 카메라 영상과 한 명의 분석 대상 클라이머를 기준으로 합니다. 홀드와 클라이머의 초기 지정은 사용자가 수행합니다. 접촉 추정은 가림 및 자세 추정 오차의 영향을 받을 수 있으며, 지지 지표는 영상 기반 추정값입니다.


## 사용한 오픈소스

- [SAM 2](https://github.com/facebookresearch/sam2)
- [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body)
- [MoGe](https://github.com/microsoft/MoGe)
- [DINOv3](https://github.com/facebookresearch/dinov3)
- [Detectron2](https://github.com/facebookresearch/detectron2)
- [utils3d](https://github.com/EasternJournalist/utils3d)

외부 소스 및 모델에는 각 프로젝트의 라이선스가 적용됩니다.
