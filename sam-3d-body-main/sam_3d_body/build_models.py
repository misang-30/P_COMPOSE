# ruff: noqa
# ============================================================
# 파이썬 내부 모듈
# ============================================================
import os # 파일/폴더 경로 처리, model_config.yaml의 위치를 찾을 때 사용
import torch


# ============================================================
# SAM 3D Body 내부 모듈 import
# ============================================================

from .models.meta_arch import SAM3DBody # 실제 SAM 3D Body 모델 클래스
# model = SAM3DBody(model_cfg)를 통해 실제 neural network 객체를 생성함

from .utils.config import get_config
# YAML 설정 파일(model_config.yaml)을 읽어서 모델 configuration 객체로 변환하는 함수
from .utils.checkpoint import load_state_dict
# checkpoint의 weight(state_dict)를
# 실제 model에 삽입하는 함수



# ============================================================
# SAM 3D Body 모델을 로드하는 핵심 함수
# ============================================================

def load_sam_3d_body(
    checkpoint_path: str = "",
    device: str = "cuda",
    mhr_path: str = "" # MHR 모델 경로 (SAM 3D Body 내부 MHR Head가 사용할 모델 asset 경로
    # Head : 딥러닝의 마지막 레이어
):

    print("Loading SAM 3D Body model...")


    # ========================================================
    # 1. model_config.yaml 위치 찾기
    # ========================================================

    # checkpoint가 있는 폴더에서
    # model_config.yaml을 먼저 찾음
    #
    # 예:
    #
    # checkpoints/
    # ├── model.ckpt
    # └── model_config.yaml
    #
    # checkpoint_path:
    # checkpoints/model.ckpt
    #
    # dirname(checkpoint_path):
    # checkpoints/
    #
    # 따라서:
    # checkpoints/model_config.yaml
    #
    # 을 찾게 됨

    model_cfg = os.path.join(
        os.path.dirname(checkpoint_path),
        "model_config.yaml"
    )


    # ========================================================
    # 2. 현재 checkpoint 폴더에 config가 없으면
    #    한 단계 상위 폴더에서 다시 찾음
    # ========================================================

    if not os.path.exists(model_cfg):

        # checkpoint 폴더의 부모 폴더에서
        # model_config.yaml을 찾음
        #
        # 예:
        #
        # checkpoints/model/model.ckpt
        #
        # 현재 폴더:
        # checkpoints/model/
        #
        # 부모 폴더:
        # checkpoints/
        #
        # 최종 탐색:
        # checkpoints/model_config.yaml

        model_cfg = os.path.join( # 딥러닝 모델이 어떤 구조로 만들어져야 하는지, 어떤 크기/백본/헤드/기본값을 써야 하는지를 적어둔 YAML 파일
            os.path.dirname(
                os.path.dirname(checkpoint_path)
            ),
            "model_config.yaml"
        )


    # ========================================================
    # 3. YAML config 파일을 Python config 객체로 변환
    # ========================================================

    model_cfg = get_config(model_cfg)

    # 즉:
    #
    # model_config.yaml
    #        ↓
    # get_config()
    #        ↓
    # model_cfg
    # 이후:
    # model_cfg.MODEL....
    # 같은 형태로 설정값에 접근 가능


    # ========================================================
    # 4. config 수정 가능 상태로 변경
    # ========================================================

    # config가 freeze 상태라면 수정할 수 없기 때문에
    # 잠시 수정 가능하도록 defrost()

    model_cfg.defrost()


    # ========================================================
    # 5. MHR 모델 경로 지정 (MHR은 SMPL 모델을 개선한  Mesh 표현 기술)
    # ========================================================

    model_cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH = mhr_path

    # 즉 SAM 3D Body 내부 MHR Head가
    # 사용할 MHR 모델 asset 경로를 설정하는 것
    #
    # demo.py에서 전달한:
    #
    # --mhr_path
    #
    # 값이 여기 들어옴


    # ========================================================
    # 6. config를 다시 수정 불가능 상태로 고정
    # ========================================================

    model_cfg.freeze()

    # 이후 실수로 config 값이 변경되는 것을 방지


    # ========================================================
    # 7. SAM 3D Body 모델 구조 생성
    # ========================================================

    model = SAM3DBody(model_cfg)

    # 중요:
    #
    # 여기서는 "모델 구조"를 만든 것이지
    # 아직 학습된 weight를 넣은 것은 아님
    #
    # 즉:
    #
    # model_cfg
    #    ↓
    # SAM3DBody(...)
    #    ↓
    # 모델 architecture 생성
    #
    # 아직 checkpoint weight는 다음 단계에서 로딩


    # ========================================================
    # 8. checkpoint 파일 로딩
    # ========================================================

    checkpoint = torch.load(
        checkpoint_path,

        # checkpoint를 처음에는 CPU 메모리로 불러옴
        map_location="cpu",

        # checkpoint 내부에 weight 외 다른 Python 객체가
        # 포함되어 있어도 로딩할 수 있도록 설정
        weights_only=False
    )


    # ========================================================
    # 9. checkpoint 내부에서 state_dict 추출
    # ========================================================

    # checkpoint가 이런 구조일 수도 있음:
    #
    # checkpoint = {
    #     "epoch": 10,
    #     "optimizer": ...,
    #     "state_dict": {...}
    # }
    #
    # 이 경우 실제 model weight는
    # checkpoint["state_dict"] 안에 있음

    if "state_dict" in checkpoint:

        state_dict = checkpoint["state_dict"]

    else:

        # checkpoint 자체가 바로 state_dict라면
        # 그대로 사용
        #
        # 예:
        #
        # checkpoint = {
        #     "layer1.weight": ...,
        #     "layer1.bias": ...,
        #     ...
        # }

        state_dict = checkpoint


    # ========================================================
    # 10. 모델에 학습된 weight 삽입
    # ========================================================

    load_state_dict(
        model,
        state_dict,
        strict=False
    )

    # 여기서:
    #
    # 모델 구조
    #    +
    # checkpoint weight
    #    ↓
    # 학습된 SAM 3D Body 모델
    #
    # 이 됨
    #
    # strict=False:
    #
    # checkpoint와 현재 모델의 parameter key가
    # 일부 완전히 일치하지 않아도
    # 가능한 weight는 로딩하도록 허용


    # ========================================================
    # 11. 모델을 지정된 device로 이동
    # ========================================================

    model = model.to(device)

    # device="cuda"
    #
    # → GPU로 모델 이동
    #
    # device="cpu"
    #
    # → CPU에서 사용


    # ========================================================
    # 12. inference 모드로 변경
    # ========================================================

    model.eval()

    # 학습(training)이 아니라 추론(inference)을 위한 모드
    #
    # 특히 Dropout, BatchNorm 등의 동작이
    # training 모드와 달라질 수 있기 때문에
    # inference 시 model.eval()을 호출함


    # ========================================================
    # 13. 모델과 config 반환
    # ========================================================
    # config는 모델의 설정값 파일이다.
    return model, model_cfg



# ============================================================
# Hugging Face에서 SAM 3D Body 모델 다운로드
# ============================================================

def _hf_download(repo_id):

    # Hugging Face Hub의
    # snapshot_download 함수를 여기서만 import
    from huggingface_hub import snapshot_download


    # ========================================================
    # 1. Hugging Face repository 전체 다운로드
    # ========================================================
    # Hugging Face는 보통 “모델/데이터셋/라이브러리 파일을 공유하는 온라인 저장소 플랫폼”입니다.


    local_dir = snapshot_download( # Hugging Face Hub에서 repo_id에 해당하는 repository를 다운로드하고, 로컬 경로를 반환
        repo_id=repo_id
    )
    # snapshot_download는 Hugging Face Hub에서 특정 repo의 최신 snapshot(버전 상태)을 로컬 폴더로 다운로드하는 함수입니다.
    # 예:
    #
    # repo_id =
    # "facebook/sam-3d-body..."
    #
    #        ↓
    #
    # Hugging Face cache 디렉터리에
    # repository 파일 다운로드
    #
    # local_dir에는 다운로드된 실제 경로가 들어감


    # ========================================================
    # 2. checkpoint와 MHR asset 경로 반환
    # ========================================================

    return (
        os.path.join(
            local_dir,
            "model.ckpt"
        ),

        os.path.join(
            local_dir,
            "assets",
            "mhr_model.pt"
        )
    )

    # 반환:
    #
    # (
    #   checkpoint 경로,
    #   MHR 모델 경로
    # )



# ============================================================
# Hugging Face repo_id만으로 SAM 3D Body 로드
# ============================================================

def load_sam_3d_body_hf(repo_id, **kwargs): # 모델이 로컬에 없으면 서버에서 가져와서 로딩하는 구조


    # ========================================================
    # 1. Hugging Face에서 필요한 파일 다운로드
    # ========================================================

    ckpt_path, mhr_path = _hf_download(repo_id)


    # ========================================================
    # 2. 앞에서 정의한 load_sam_3d_body() 호출
    # ========================================================

    return load_sam_3d_body(
        checkpoint_path=ckpt_path,
        mhr_path=mhr_path
    )