# 설치 및 실행 문제 해결

아래 소스 수정은 해당 오류가 발생한 경우에만 적용합니다. 수정 전 원본 파일을 백업합니다.

## 1. MoGe2 설치 버전 충돌

새 환경에서는 제거할 필요가 없습니다. 기존 설치 실패로 잘못된 MoGe/utils3d가 들어간 경우에만 활성화된 COMPOSE 환경에서 다음을 실행한 후 [설치 가이드 7단계](INSTALLATION.md#7-moge2-및-utils3d-설치)를 다시 수행합니다.

```bash
python -m pip uninstall -y moge utils3d utils3d_moge flex-gemm
```

`pipeline`을 MoGe 설치 과정에서 따로 설치했다면 그때만 제거합니다.

```bash
python -m pip uninstall -y pipeline
```

다시 설치한 뒤 PyTorch 2.3.1+cu121, torchvision 0.18.1+cu121이 유지되었는지 확인합니다.

## 2. MoGe2 CPU / GPU device mismatch

다음 오류가 발생할 경우 MoGe2의 텐서 device를 확인합니다.

```text
RuntimeError: Expected all tensors to be on the same device,
but found at least two devices, cuda:0 and cpu!
```

활성화된 Conda 환경에서 MoGe2의 설치 경로를 확인합니다.

```bash
MOGE_FILE=$(python -c 'import moge.model.v2 as m; print(m.__file__)')
printf '%s\n' "$MOGE_FILE"
cp "$MOGE_FILE" "$MOGE_FILE.bak"
nano "$MOGE_FILE"
```

`intrinsics_from_focal_center` 호출에서 아래 코드가 있는지 확인합니다.

```python
intrinsics = utils3d.torch.intrinsics_from_focal_center(
    fx, fy, 0.5, 0.5
)
```

변경:

```python
intrinsics = utils3d.torch.intrinsics_from_focal_center(
    fx,
    fy,
    torch.full_like(fx, 0.5),
    torch.full_like(fy, 0.5),
)
```

principal point를 `fx`, `fy`와 같은 device 및 dtype의 텐서로 생성하는 수정입니다. 해당 코드가 이미 수정되어 있거나 구조가 다르다면 중복 적용하지 마십시오. 패키지를 다시 설치하면 수정이 사라질 수 있습니다.

## 3. DINOv3 AMP API 호환성

DINOv3의 AMP API가 PyTorch 2.3.1과 충돌할 경우 다음과 같이 수정합니다.

먼저 실제 오류 메시지와 캐시 경로를 확인합니다. 첫 추론에서 코드가 다운로드된 후 파일이 생성됩니다.

```bash
DINO_FILE="$(python -c 'import torch; print(torch.hub.get_dir())')/facebookresearch_dinov3_main/dinov3/eval/segmentation/models/utils/ms_deform_attn.py"
printf '%s\n' "$DINO_FILE"
ls "$DINO_FILE"
```

파일이 있고 아래와 같은 API 관련 오류가 발생한 경우에만 수정합니다.

```bash
cp "$DINO_FILE" "$DINO_FILE.bak"
nano "$DINO_FILE"
```

기존 import:

```python
from torch.amp import custom_fwd, custom_bwd
```

변경:

```python
from torch.cuda.amp import custom_fwd, custom_bwd
```

기존 decorator:

```python
@custom_fwd(device_type="cuda", cast_inputs=torch.float32)
@custom_bwd(device_type="cuda")
```

각각 다음으로 변경합니다. 두 decorator는 원래 붙어 있던 함수 위치에 각각 적용합니다.

```python
@custom_fwd(cast_inputs=torch.float32)
@custom_bwd
```

torch hub 캐시를 갱신하면 수정 내용이 사라질 수 있습니다. DINOv3의 commit은 고정되어 있지 않으므로 코드가 변경된 경우 호환성을 확인합니다.

## 4. Detectron2 빌드 실패

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda)"
which nvcc
nvcc --version
gcc-12 --version
g++-12 --version
printf '%s\n' "$CC" "$CXX" "$CUDAHOSTCXX" "$CUDA_HOME"
```

CUDA Toolkit 12.1과 GCC 12가 선택되었는지 확인합니다. 새 터미널에서는 `export` 설정을 다시 해야 합니다. [설치 가이드 6단계](INSTALLATION.md#6-gcc-12--g-12-설정-및-detectron2-설치)를 참고합니다.

## 5. SAM 2 설치 실패

`FileNotFoundError: README.md`가 발생하면 `1_HoldMap/third_party/sam2/setup.py`와 같은 폴더에 upstream README가 존재하는지 확인합니다. 필요한 파일의 복구 절차는 [설치 가이드 10단계](INSTALLATION.md#10-sam-2-소스-및-설치)에 있습니다.

SAM 2 설치 후 PyTorch 버전이 바뀌지 않도록 `SAM2_BUILD_CUDA=0`, `--no-deps`, `--no-build-isolation`을 유지합니다.

## 6. CUDA unavailable / 패키지 충돌

```bash
nvidia-smi
which python
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.is_available())"
```

활성화된 Conda 환경, NVIDIA 드라이버, CUDA wheel 버전을 확인합니다. 패키지 설치 충돌이 발생하면 `constraints.txt`와 `docs/development-packages.txt`를 참고하여 원인을 파악합니다. `development-packages.txt`는 참고용 패키지 목록입니다. PyTorch와 NumPy 사이의 변환 오류도 실제 추론 전 확인해야 합니다.

## 7. 모델 파일 누락 / 다운로드 실패

SAM 3D Body는 Hugging Face 모델 접근 승인과 라이선스 동의가 필요합니다. 모델 파일을 지정된 경로에 배치하고 `python scripts/check_environment.py`로 확인합니다. 토큰 및 대용량 체크포인트는 Git에 커밋하지 않습니다.

## 8. Qt / OpenGL 오류 및 메모리 부족

- Qt xcb, EGL, OpenGL 관련 오류: Ubuntu GUI 세션, NVIDIA 드라이버, 설치 가이드의 시스템 라이브러리를 확인합니다. SSH/headless 환경은 검증하지 않았습니다.
- CUDA out of memory 또는 RAM 부족: 다른 GPU 작업을 종료하고 짧은 영상으로 확인합니다. 현재 앱의 기본 추적 chunk는 400, 자세 추정 stride는 6입니다. 변경하려면 `4_Dashboard_PyQt/analysis_pipeline.py`의 해당 설정을 확인하십시오. 설정 변경은 결과 및 처리 시간에 영향을 줄 수 있습니다.
- 접촉 판정 오류: 모델 파일 및 scikit-learn 1.9.1을 확인합니다.
