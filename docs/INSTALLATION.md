# COMPOSE 설치 가이드

Ubuntu 24.04 LTS 및 NVIDIA GPU 기준 설치 방법입니다. 각 단계의 설치 확인 명령을 실행한 후 다음 단계로 진행합니다.

## 0. 개발 환경 및 준비 사항

| 구성 요소 | 개발 환경 기록 |
|---|---|
| OS | Ubuntu 24.04 LTS |
| GPU | NVIDIA GeForce RTX 3060 12 GB |
| NVIDIA Driver | 580.178.04 (드라이버 지원 CUDA 13.0) |
| Python | 3.11 (기록: 3.11.17) |
| PyTorch / torchvision / torchaudio | 2.3.1+cu121 / 0.18.1+cu121 / 2.3.1+cu121 |
| CUDA Toolkit | 12.1 |
| PyQt6 | 6.11.0 |
| scikit-learn | 1.9.1 |

NVIDIA 드라이버, Conda(Miniconda 등), 인터넷 연결 및 모델 저장 공간이 필요합니다. 위 표는 개발 환경이며, 최소 요구 사양과 다른 OS에서의 실행은 확인되지 않았습니다.

```bash
nvidia-smi
conda --version
```

`nvidia-smi`에 GPU가 표시되는지 확인합니다. 여기의 CUDA Version은 드라이버가 지원하는 CUDA 버전이며, 아래에서 설치할 PyTorch CUDA 빌드 및 CUDA Toolkit 버전과 동일할 필요는 없습니다.

Ubuntu 시스템 패키지 설치:

```bash
sudo apt update
sudo apt install git build-essential ffmpeg libgl1 libegl1 libglib2.0-0t64 libxcb-cursor0
```

GitHub에서 이 저장소를 clone하거나 ZIP으로 내려받아 압축을 풉니다. **README.md가 있는 프로젝트 최상위 디렉터리에서** 터미널을 열고 이후 명령을 실행합니다. 명령의 경로는 이 위치를 기준으로 합니다.

```bash
pwd
ls README.md environment.yml requirements.txt constraints.txt
```

## 1. Conda 환경 생성

```bash
conda env create -f environment.yml
conda activate compose
python --version
```

정상 출력 예: `Python 3.11.x`.

`environment.yml`은 Python 및 기본 빌드 도구만 설치합니다. PyTorch 및 나머지 패키지는 아래 순서로 설치해야 합니다. 이미 `compose` 환경이 존재한다면 덮어쓰지 말고 새 이름으로 생성하십시오.

```bash
# 기존 compose 환경이 있을 때만 위 명령 대신 실행
conda env create -f environment.yml -n compose_release_test
conda activate compose_release_test
```

이후 모든 설치 및 실행 명령은 선택한 환경이 활성화된 상태에서 수행합니다.

## 2. pip / setuptools 설정

`pkg_resources` 호환성을 위해 setuptools를 81 미만으로 설치합니다.

```bash
python -m pip install --upgrade pip wheel
python -m pip install 'setuptools<81'
python -c "import pkg_resources; print('pkg_resources OK')"
```

정상 출력: `pkg_resources OK` (deprecation warning은 표시될 수 있습니다).

## 3. PyTorch 2.3.1 + CUDA 12.1 설치

```bash
python -m pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 \
  --index-url https://download.pytorch.org/whl/cu121
```

확인:

```bash
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

개발 환경의 정상 출력 예:

```text
PyTorch: 2.3.1+cu121
torchvision: 0.18.1+cu121
CUDA: 12.1
CUDA available: True
GPU: NVIDIA GeForce RTX 3060
```

이후 pip 설치에는 `constraints.txt`를 사용하여 PyTorch 버전을 유지합니다.

## 4. CUDA Toolkit 12.1 확인 및 설치

PyTorch CUDA wheel에는 추론에 필요한 런타임이 포함되지만 Detectron2 CUDA 확장 컴파일에는 `nvcc`가 필요합니다.

```bash
nvcc --version
```

`Cuda compilation tools, release 12.1`이 출력되면 다음 단계로 이동합니다. `nvcc`가 없거나 다른 버전이면 활성화된 Conda 환경에 Toolkit을 설치합니다.

```bash
conda install cuda -c nvidia/label/cuda-12.1.0 -y
which nvcc
nvcc --version
```

정상 출력 예:

```text
.../envs/compose/bin/nvcc
Cuda compilation tools, release 12.1, V12.1.66
```

설치 후에도 `torch.version.cuda`가 `12.1`인지 확인합니다.

## 5. SAM 3D Body 및 애플리케이션 Python 의존성

`requirements.txt`로 SAM 3D Body, SAM 2, PyQt6 및 접촉 판정에 필요한 Python 패키지를 설치합니다. Git 기반 패키지는 이후 단계에서 설치합니다.

```bash
python -m pip install -r requirements.txt -c constraints.txt
```

확인:

```bash
python -c "import torch, torchvision, cv2, numpy, pandas, sklearn, pyrender; print(torch.__version__, torchvision.__version__); print('OpenCV:', cv2.__version__); print('NumPy:', numpy.__version__); print('scikit-learn:', sklearn.__version__)"
python -m pip check
```

scikit-learn은 `1.9.1`이어야 합니다. 이 버전은 배포용 접촉 판정 pickle 모델을 학습할 때 사용한 버전입니다.

패키지 충돌 시 [문제 해결](TROUBLESHOOTING.md)을 확인합니다. [개발 환경 전체 패키지 기록](development-packages.txt)은 참고용이며 그대로 일괄 설치하는 파일이 아닙니다.

## 6. GCC 12 / G++ 12 설정 및 Detectron2 설치

Detectron2의 CUDA 확장을 컴파일하기 위해 GCC 12와 G++ 12를 설치합니다. 시스템 기본 컴파일러는 변경하지 않습니다.

```bash
gcc --version
g++ --version
sudo apt install gcc-12 g++-12
gcc-12 --version
g++-12 --version
```

현재 터미널에만 컴파일러를 지정합니다.

```bash
export CC=/usr/bin/gcc-12
export CXX=/usr/bin/g++-12
export CUDAHOSTCXX=/usr/bin/g++-12
printf '%s\n' "$CC" "$CXX" "$CUDAHOSTCXX"
```

CUDA Toolkit을 Conda로 설치했다면 `CUDA_HOME`이 잘못된 시스템 CUDA를 가리키지 않는지 확인합니다. 필요할 때만 다음을 설정합니다.

```bash
# nvcc가 $CONDA_PREFIX/bin/nvcc에 있을 때
export CUDA_HOME="$CONDA_PREFIX"
```

다음 commit의 Detectron2를 설치합니다.

```bash
python -m pip install ninja -c constraints.txt
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git@a1ce2f956a1d2212ad672e3c47d53405c2fe4312' \
  --no-build-isolation --no-deps -c constraints.txt
```

확인:

```bash
python -c "import detectron2; print('Detectron2 OK')"
python -c "from detectron2 import _C; print('Detectron2 extension OK')"
```

COMPOSE는 SAM 2의 Bounding Box를 사용하므로 자세 추정 시 ViTDet을 실행하지 않습니다. Detectron2는 SAM 3D Body 개발 환경의 구성 요소입니다. 빌드 실패 시 [문제 해결](TROUBLESHOOTING.md)을 참고합니다.

## 7. MoGe2 및 utils3d 설치

MoGe2는 카메라 내부 파라미터 추정에 사용합니다. PyTorch 2.3.1과의 호환성을 위해 다음 commit을 설치합니다.

새 Conda 환경에서는 기존 패키지를 제거할 필요가 없습니다. 이전 설치 실패로 다른 버전이 설치된 경우에만 [문제 해결](TROUBLESHOOTING.md)의 제거 절차를 따릅니다.

```bash
python -m pip install \
  'git+https://github.com/microsoft/MoGe.git@87ff6bbd4ee06588a5609ca7e913ca157509fe9d' \
  -c constraints.txt
```

MoGe2에 필요한 `utils3d`를 설치합니다.

```bash
python -m pip install \
  'git+https://github.com/EasternJournalist/utils3d.git@c5daf6f6c244d251f252102d09e9b7bcef791a38' \
  -c constraints.txt
```

확인:

```bash
python -c "import moge; print('MoGe OK')"
python -c "from moge.model.v2 import MoGeModel; import utils3d; print('depth_to_points:', hasattr(utils3d.torch, 'depth_to_points')); print('intrinsics_from_focal_center:', hasattr(utils3d.torch, 'intrinsics_from_focal_center'))"
python -c "import torch; print(torch.__version__); print(torch.version.cuda)"
python -m pip check
```

정상 출력 예:

```text
MoGe OK
depth_to_points: True
intrinsics_from_focal_center: True
2.3.1+cu121
12.1
```

### 7.1 MoGe2 모델 가중치 다운로드

기존 `Ruicheng/moge-2-vitl-normal` 저장소의 가중치가 제거되어 다운로드 시 HTTP 404 오류가 발생합니다. 이전된 [Microsoft 공식 모델 저장소](https://huggingface.co/microsoft/moge-2-vitl-normal)를 사용합니다. 모델 가중치의 라이선스는 공식 모델 페이지에서 확인하십시오.

저장소 최상위 디렉터리에서 모델 가중치를 다운로드합니다.

```bash
hf download microsoft/moge-2-vitl-normal model.pt \
  --local-dir sam-3d-body-main/checkpoints/moge-2-vitl-normal
```

```bash
ls -lh sam-3d-body-main/checkpoints/moge-2-vitl-normal/model.pt
export SAM3D_FOV_PATH="$PWD/sam-3d-body-main/checkpoints/moge-2-vitl-normal/model.pt"
```

모델 로딩 확인:

```bash
python - <<'PYCODE'
import os
from moge.model.v2 import MoGeModel
model = MoGeModel.from_pretrained(os.environ["SAM3D_FOV_PATH"]).to("cuda").eval()
print("MoGe2 model loading: OK")
PYCODE
```

추론 중 CPU/GPU device mismatch 오류가 발생하면 [MoGe2 패치](TROUBLESHOOTING.md#2-moge2-cpu--gpu-device-mismatch)를 적용합니다.

> COMPOSE는 SAM 2와 SAM 3D Body를 사용합니다. SAM 3는 설치할 필요가 없습니다.

## 8. SAM 3D Body 체크포인트 다운로드

`sam-3d-body-main/`에는 SAM 3D Body 소스 및 외부 bbox 기반 추론 코드가 포함되어 있습니다. 모델 가중치는 Git 저장소에 포함하지 않습니다.

1. [SAM 3D Body DINOv3 모델 페이지](https://huggingface.co/facebook/sam-3d-body-dinov3)에서 라이선스를 확인하고 접근 권한을 신청합니다.
2. 접근이 승인되면 Hugging Face CLI에 로그인합니다. 토큰은 Git에 올리지 않습니다.
3. 저장소 최상위 디렉터리에서 아래 명령을 실행합니다.

```bash
hf auth login
hf download facebook/sam-3d-body-dinov3 \
  --local-dir sam-3d-body-main/checkpoints/sam-3d-body-dinov3
```

필수 경로:

```text
sam-3d-body-main/checkpoints/sam-3d-body-dinov3/
├── model.ckpt
├── model_config.yaml
└── assets/
    └── mhr_model.pt
```

```bash
ls -lh sam-3d-body-main/checkpoints/sam-3d-body-dinov3/model.ckpt
ls -lh sam-3d-body-main/checkpoints/sam-3d-body-dinov3/model_config.yaml
ls -lh sam-3d-body-main/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt
```

세 파일이 존재하는지 확인합니다. DINOv3 backbone은 첫 추론 시 `torch.hub.load`를 통해 다운로드됩니다. PyTorch 2.3.1과 DINOv3의 AMP API가 충돌할 수 있습니다. 해당 오류가 발생할 경우 [DINOv3 패치](TROUBLESHOOTING.md#3-dinov3-amp-api-호환성)를 적용합니다. 캐시가 생기기 전에는 해당 파일이 존재하지 않을 수 있습니다.

## 9. PyQt6 확인

PyQt6는 5단계에서 같은 Conda 환경에 설치됩니다. 확인이 실패하고 설치가 누락된 경우에만 재설치합니다.

```bash
python -c "from PyQt6.QtWidgets import QApplication; from PyQt6.QtMultimedia import QMediaPlayer; print('PyQt6 OK')"
```

필요 시:

```bash
python -m pip install PyQt6==6.11.0 -c constraints.txt
```

## 10. SAM 2 소스 및 설치

SAM 2 소스는 `1_HoldMap/third_party/sam2/`에 포함되어 있습니다.

사용한 commit:
`c2ec8e14a185632b0a5d8b161928ceb50197eddc`

### 10.1 소스 준비

**SAM 2 소스가 포함된 경우** 기존 소스를 유지합니다. 설치에 필요한 `README.md` 및 체크포인트 다운로드 스크립트가 없으면 다음 절차로 복구합니다.

```bash
SAM2_DIR="$PWD/1_HoldMap/third_party/sam2"
# 이미 포함된 소스의 setup.py 확인
ls "$SAM2_DIR/setup.py"
```

`README.md` 또는 다운로드 스크립트가 없을 때만:

```bash
SAM2_TMP=$(mktemp -d)
git clone https://github.com/facebookresearch/sam2.git "$SAM2_TMP"
git -C "$SAM2_TMP" checkout c2ec8e14a185632b0a5d8b161928ceb50197eddc
mkdir -p "$SAM2_DIR/checkpoints"
if [ ! -f "$SAM2_DIR/README.md" ]; then
  cp "$SAM2_TMP/README.md" "$SAM2_DIR/README.md"
fi
if [ ! -f "$SAM2_DIR/checkpoints/download_ckpts.sh" ]; then
  cp "$SAM2_TMP/checkpoints/download_ckpts.sh" "$SAM2_DIR/checkpoints/download_ckpts.sh"
fi
```

**SAM 2 소스가 포함되지 않은 경우에만** (해당 경로가 없거나 비어 있는 경우) 위 복구 대신 고정 commit을 clone합니다.

```bash
mkdir -p 1_HoldMap/third_party
git clone https://github.com/facebookresearch/sam2.git 1_HoldMap/third_party/sam2
git -C 1_HoldMap/third_party/sam2 checkout c2ec8e14a185632b0a5d8b161928ceb50197eddc
```


### 10.2 SAM 2 설치

CUDA 확장 빌드를 비활성화하고 기존 PyTorch 버전을 유지한 상태로 설치합니다.

```bash
SAM2_BUILD_CUDA=0 python -m pip install -e ./1_HoldMap/third_party/sam2 \
  --no-deps --no-build-isolation -c constraints.txt
```

```bash
python -c "import sam2; print('SAM2 OK'); print(sam2.__file__)"
python -c "import torch, torchvision; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
python -m pip check
```

SAM 2의 선택적 CUDA 확장을 비활성화하므로 일부 마스크 후처리 기능은 제한될 수 있습니다.

### 10.3 SAM 2.1 체크포인트 다운로드

```bash
cd 1_HoldMap/third_party/sam2/checkpoints
bash download_ckpts.sh
cd ../../../..
```

원본 다운로드 스크립트는 여러 SAM 2.1 가중치를 내려받을 수 있습니다. COMPOSE에서 실제 사용하는 것은 base plus 모델 하나입니다. 나머지는 필요하지 않습니다. 공식 SAM 2 저장소에서 base plus만 직접 받아도 됩니다.

```text
1_HoldMap/third_party/sam2/checkpoints/sam2.1_hiera_base_plus.pt
```

```bash
ls -lh 1_HoldMap/third_party/sam2/checkpoints/sam2.1_hiera_base_plus.pt
```

## 11. 접촉 판정 모델 확인

```bash
python -c "import sklearn; print(sklearn.__version__)"
ls -lh 2_Hold_Usage/_2_Learned/models/gbdt_seed0_all.pkl
ls -lh 2_Hold_Usage/_2_Learned/models/model_info.json
```

scikit-learn 버전이 `1.9.1`이고 두 모델 파일이 존재하는지 확인합니다. 접촉 판정에는 해당 모델 파일이 필요합니다.

## 12. 전체 환경 검증

저장소 최상위 디렉터리에서 실행합니다.

```bash
python -m pip check
which nvcc
nvcc --version
ls -lh sam-3d-body-main/checkpoints/moge-2-vitl-normal/model.pt
python scripts/check_environment.py
```

검사 스크립트는 패키지 import, CUDA, 버전 및 모델 파일을 확인합니다. `[FAIL]` 항목이 있다면 해당 설치 단계를 확인합니다.

### 12.1 환경 검증 시 알려진 경고 및 예외 사항

#### Detectron2 / iopath 버전 불일치

```text
detectron2 0.6 has requirement iopath<0.1.10,>=0.1.7, but you have iopath 0.1.10.
```

`python -m pip check`에서 위 의존성 불일치가 보고될 수 있습니다. 검증 환경에서 Detectron2 import는 정상적으로 확인되었습니다. 실제 실행에 문제가 없다면 기존 패키지 버전을 유지합니다. 이 메시지는 의존성 요구 조건이 충족되었다는 의미는 아닙니다.

#### utils3d 환경 검사 실패

```text
[FAIL] utils3d No module named 'utils3d.__version__'
```

버전 정보 확인 과정에서 발생하는 오류입니다. 다음 명령으로 COMPOSE에서 사용하는 주요 함수의 import 여부를 별도로 확인합니다.

```bash
python - <<'PYCODE'
import utils3d
from utils3d.torch import depth_to_points
from utils3d.torch import intrinsics_from_focal_center
print("utils3d functional test: OK")
PYCODE
```

정상 출력: `utils3d functional test: OK`.

검증 환경에서는 위 함수의 import가 정상적으로 확인되었습니다. 이 결과는 실제 추론 성공을 보장하지는 않으므로 다른 `[FAIL]` 항목이 없고 실제 추론에도 문제가 없는 경우에만 해당 버전 확인 오류를 예외로 처리합니다. 이외의 `[FAIL]` 항목은 해당 설치 단계 및 의존성을 확인합니다.

## 13. COMPOSE 실행

```bash
export SAM3D_FOV_PATH="$PWD/sam-3d-body-main/checkpoints/moge-2-vitl-normal/model.pt"
python 4_Dashboard_PyQt/dashboard_v1_5.py
```

새 터미널에서 실행할 때도 Conda 환경을 활성화한 후 저장소 최상위 디렉터리에서 `SAM3D_FOV_PATH`를 다시 설정합니다.

처음에는 짧은 클라이밍 영상으로 홀드 맵 프레임 선택 → 홀드 지정 → 클라이머 추적 → 자세/메시 추정 → 접촉 추정까지 실행합니다. DINOv3의 첫 다운로드가 발생할 수 있습니다. 문제가 발생하면 [TROUBLESHOOTING.md](TROUBLESHOOTING.md)를 확인하십시오.

자세한 조작은 [USER_GUIDE.md](USER_GUIDE.md)를 참고합니다.

> 본 설치 절차는 Ubuntu 24.04 LTS 및 NVIDIA GeForce RTX 3060 12 GB 환경에서 새 Conda 환경을 생성하여 재설치하였으며, 실제 클라이밍 영상을 대상으로 전체 파이프라인의 정상 동작을 확인하였습니다.
알려진 환경 검증 경고 및 예외 사항은 12.1절을 참고하십시오.  다른 운영체제 및 GPU 환경에서의 동작은 검증하지 않았습니다.
