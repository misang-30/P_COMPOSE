# ruff: noqa


# ============================================================
# Python type hint 관련 라이브러리
# ============================================================

from typing import Optional, Union

# Optional[X]
# → X 타입일 수도 있고 None일 수도 있음
#
# 예:
# bboxes: Optional[np.ndarray] = None
# → np.ndarray 타입일 수도 있고
# → None일 수도 있음
#
# 아래 둘 다 허용된다.
# bboxes = np.array([[1, 2, 3, 4]])
# bboxes = None

# Union[A, B]
# → A 또는 B 둘 중 하나의 타입
#
# 예:
# img: Union[str, np.ndarray]
#
# → 이미지 파일 경로(str)를 받을 수도 있고
# → 이미 읽어놓은 numpy image를 받을 수도 있음


# ============================================================
# 기본 라이브러리
# ============================================================

import cv2
# OpenCV
# RGB ↔ BGR 변환 등에 사용

import numpy as np
# numpy 배열 처리

import torch
# PyTorch
# GPU cache, inference 등을 사용


# ============================================================
# SAM 3D Body용 이미지 전처리 모듈
# ============================================================

from sam_3d_body.data.transforms import (
    Compose,
    GetBBoxCenterScale,
    TopdownAffine,
    VisionTransformWrapper,
)

# Compose
# → 여러 transform을 순서대로 묶어주는 역할
#
# 예:
#
# bbox 중심/크기 계산
#       ↓
# 이미지 crop / resize
#       ↓
# Tensor 변환


# GetBBoxCenterScale
# → bounding box를 이용해서
#   bbox 중심(center)과 크기(scale)를 계산


# TopdownAffine
# → bbox를 중심으로 사람 영역을 crop하고
#   모델 입력 크기로 변환


# VisionTransformWrapper
# → torchvision transform을
#   SAM 3D Body 데이터 구조에 적용하기 위한 wrapper


# ============================================================
# 데이터 관련 utility
# ============================================================

from sam_3d_body.data.utils.io import load_image # 이미지 파일 경로를 실제 image array로 읽음
from sam_3d_body.data.utils.prepare_batch import prepare_batch 
# 이미지, bbox, mask 등을 SAM 3D Body 모델이 받을 수 있는 batch 형태로 변환


from sam_3d_body.utils import recursive_to
# dictionary/list 내부에 들어있는 tensor들을
# 한꺼번에 GPU/CPU 또는 numpy 등으로 변환하기 위한 함수


from torchvision.transforms import ToTensor
# numpy/PIL 이미지를 PyTorch Tensor로 변환


# ============================================================
# SAM3DBodyEstimator
# ============================================================

class SAM3DBodyEstimator:

    # ========================================================
    # 생성자
    # ========================================================

    def __init__(
        self,
        sam_3d_body_model,
        model_cfg,
        human_detector=None,
        human_segmentor=None,
        fov_estimator=None,
    ):
        # --------------------------------------------------------------------------
        # 고정 카메라용 Camera Intrinsic Cache
        # --------------------------------------------------------------------------
        #
        # 클라이밍 영상은 하나의 고정 카메라로 촬영하기 때문에
        # 영상 전체에서 카메라 intrinsic 값은 동일하다고 가정한다.
        #
        # 첫 번째 프레임에서 MoGe2를 이용해 intrinsic을 구한 뒤
        # CPU 메모리에 저장하고 이후 프레임에서는 이 값을 재사용한다.
        #
        # 초기에는 아직 계산하지 않았으므로 None
        
        self.cached_cam_int = None

        # SAM 3D Body model이 올라가 있는 device
        # 예: cuda
        self.device = sam_3d_body_model.device


        # 실제 SAM 3D Body 모델과 config 저장
        self.model = sam_3d_body_model
        self.cfg = model_cfg


        # 사람 detector
        # demo.py 기본값 → ViTDet
        self.detector = human_detector


        # 사람 segmentor
        # demo.py 기본값 → SAM2
        self.sam = human_segmentor


        # FOV / camera intrinsic estimator
        # demo.py 기본값 → MoGe2
        self.fov_estimator = fov_estimator


        # 손목 각도 threshold
        #
        # 나중에 body 결과를 보고
        # hand decoder를 처리하는 과정에서 사용되는 값
        self.thresh_wrist_angle = 1.4


        # ====================================================
        # Mesh 시각화를 위한 face 정보
        # ====================================================

        self.faces = self.model.head_pose.faces.cpu().numpy()

        # Mesh는 vertex만 있다고 표면이 만들어지는 것이 아님.
        #
        # 예:
        #
        # vertex 1 ------ vertex 2
        #       \        /
        #        vertex 3
        #
        # 이런 식으로 어떤 vertex 3개가 하나의 삼각형(face)을
        # 만드는지를 나타내는 topology 정보
        #
        # 이후 demo.py의:
        #
        # visualize_sample_together(..., estimator.faces)
        #
        # 에 사용됨.


        # ====================================================
        # 보조 모델 존재 여부 확인
        # ====================================================

        if self.detector is None:
            print("No human detector is used...")

        if self.sam is None:
            print("Mask-condition inference is not supported...")

        if self.fov_estimator is None:
            print("No FOV estimator... Using the default FOV!")


        # ====================================================
        # Body 입력용 preprocessing pipeline
        # ====================================================

        self.transform = Compose(
            [
                # bbox → center / scale 계산
                GetBBoxCenterScale(),

                # bbox 영역을 모델 입력 크기로 crop/resize
                TopdownAffine(
                    input_size=self.cfg.MODEL.IMAGE_SIZE,
                    use_udp=False
                ),

                # 최종적으로 PyTorch Tensor 변환
                VisionTransformWrapper(ToTensor()),
            ]
        )


        # ====================================================
        # Hand 입력용 preprocessing pipeline
        # ====================================================

        self.transform_hand = Compose(
            [
                # 손 bbox 주변까지 약간 포함하도록
                # padding=0.9 사용
                GetBBoxCenterScale(padding=0.9),

                TopdownAffine(
                    input_size=self.cfg.MODEL.IMAGE_SIZE,
                    use_udp=False
                ),

                VisionTransformWrapper(ToTensor()),
            ]
        )


    # ========================================================
    # 추론 함수
    # ========================================================

    @torch.no_grad()

    # @torch.no_grad()
    #
    # Python decorator 문법.
    #
    # 이 함수 내부에서는 gradient 계산 및
    # computation graph 저장을 하지 않음.
    #
    # 학습이 아니라 inference이므로
    # gradient가 필요하지 않기 때문.
    #
    # GPU를 사용하지 않는다는 의미는 아님.
    # 연산은 여전히 GPU(cuda)에서 수행 가능.

    def process_one_image(
        self,

        # 이미지 파일 경로 또는 numpy image
        img: Union[str, np.ndarray],

        # 이미 bbox를 알고 있으면 직접 전달 가능
        bboxes: Optional[np.ndarray] = None,

        # 이미 segmentation mask를 알고 있으면 직접 전달 가능
        masks: Optional[np.ndarray] = None,

        # 이미 camera intrinsic을 알고 있으면 직접 전달 가능
        cam_int: Optional[np.ndarray] = None,

        # detector에서 찾을 object category
        # 사람 category ID
        det_cat_id: int = 0,

        # detector confidence threshold
        bbox_thr: float = 0.5,

        # Non-Maximum Suppression threshold
        nms_thr: float = 0.3,

        # SAM2 mask를 사용할지 여부
        use_mask: bool = False,

        # inference 방법
        inference_type: str = "full",
    ):

        """
        Perform model prediction in top-down format:
        assuming input is a full image.

        Args:

            img:
                이미지 경로 또는 numpy 이미지

            bboxes:
                외부에서 미리 계산된 bbox
                존재하면 detector를 실행하지 않음

            masks:
                외부에서 미리 계산된 segmentation mask

                존재하면 SAM2를 실행하지 않음

            det_cat_id:
                detector category

            bbox_thr:
                bounding box confidence threshold

            nms_thr:
                Non-Maximum Suppression threshold

            inference_type:

                full
                → body + hand decoder 모두 사용

                body
                → body decoder만 사용
                   단, 결과 자체는 full body 형태

                hand
                → hand decoder만 사용
        """



        # --------------------------------------------------------------------------
        # 이전 프레임에서 사용했던 GPU 메모리 정리
        # --------------------------------------------------------------------------
        #
        # SAM 3D Body는 한 프레임씩 독립적으로 추론하기 때문에
        # 이전 프레임의 batch / embedding / output을 계속 가지고 있을 필요가 없다.
        #
        # RTX 3060처럼 VRAM이 제한된 GPU에서는
        # 이전 프레임의 임시 Tensor가 남아 있으면 다음 프레임에서
        # ViTDet이 추가 메모리를 확보하지 못하고 CUDA OOM이 발생할 수 있다.
        #
        self.batch = None
        self.image_embeddings = None
        self.output = None
        self.prev_prompt = []

        # PyTorch가 사용하지 않는 CUDA 캐시 메모리를 반환한다.
        #
        # 주의:
        # 현재 어떤 Tensor가 실제로 참조되고 있다면 그 Tensor는 삭제되지 않는다.
        # 사용하지 않는 cache 영역만 정리한다.
        torch.cuda.empty_cache()




        # ====================================================
        # 2. 이미지 불러오기
        # ====================================================

        if type(img) == str:

            # img가 파일 경로인 경우
            #
            # 예:
            #
            # "./images/001.jpg"
            #
            # 실제 numpy image로 읽음

            img = load_image(
                img,
                backend="cv2",
                image_format="bgr"
            )

            image_format = "bgr"


        else:

            # 이미 numpy array로 이미지가 들어온 경우
            #
            # 이 코드는 해당 이미지가 RGB라고 가정함

            print(
                "####### Please make sure "
                "the input image is in RGB format"
            )

            image_format = "rgb"


        # 이미지 높이와 너비
        height, width = img.shape[:2]


        # ====================================================
        # 3. 사람 Bounding Box 결정
        # ====================================================

        # 경우는 크게 세 가지
        #
        # ① 사용자가 bbox 직접 제공
        # ② detector로 사람 bbox 검출
        # ③ detector도 없으면 이미지 전체 사용


        # ----------------------------------------------------
        # 3-1. bbox가 외부에서 이미 주어진 경우
        # ----------------------------------------------------

        if bboxes is not None:

            # bbox 형태를
            #
            # N × 4
            #
            # 형태로 변환
            #
            # [x1, y1, x2, y2]

            boxes = bboxes.reshape(-1, 4)

            self.is_crop = True


        # ----------------------------------------------------
        # 3-2. bbox가 없고 detector가 있는 경우
        # ----------------------------------------------------

        elif self.detector is not None:

            # detector는 BGR image를 사용하므로
            # RGB로 들어왔다면 BGR로 변환

            if image_format == "rgb":

                img = cv2.cvtColor(
                    img,
                    cv2.COLOR_RGB2BGR
                )

                image_format = "bgr"


            print("Running object detector...")


            # ================================================
            # Human Detection
            # ================================================

            boxes = self.detector.run_human_detection(
                img,

                det_cat_id=det_cat_id,

                # confidence threshold
                bbox_thr=bbox_thr,

                # 중복 bbox 제거 threshold
                nms_thr=nms_thr,

                # 사람을 못 찾더라도
                # 전체 이미지를 bbox로 사용하지 않음
                default_to_full_image=False,
            )


            print("Found boxes:", boxes)

            self.is_crop = True


        # ----------------------------------------------------
        # 3-3. bbox도 없고 detector도 없는 경우
        # ----------------------------------------------------

        else:

            # 전체 이미지를 하나의 bbox로 사용
            #
            # 좌상단:
            # (0, 0)
            #
            # 우하단:
            # (width, height)

            boxes = np.array(
                [0, 0, width, height]
            ).reshape(1, 4)

            self.is_crop = False


        # ====================================================
        # 4. 사람이 하나도 검출되지 않은 경우 종료
        # ====================================================

        if len(boxes) == 0:

            return []


        # ====================================================
        # 5. 이미지 형식을 RGB로 통일
        # ====================================================

        # 이후 SAM2 등의 모델은 RGB image를 기대함

        if image_format == "bgr":

            img = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )


        # ====================================================
        # 6. Segmentation Mask 준비
        # ====================================================

        masks_score = None


        # ----------------------------------------------------
        # 6-1. 사용자가 mask를 직접 제공한 경우
        # ----------------------------------------------------

        if masks is not None:

            print(f"Using provided masks: {masks.shape}")


            # mask를 직접 입력하려면
            # bbox도 같이 제공되어야 함

            assert (
                bboxes is not None
            ), "Mask-conditioned inference requires bboxes input!"


            # mask shape을:
            #
            # N × Height × Width × 1
            #
            # 로 맞춤

            masks = masks.reshape(
                -1,
                height,
                width,
                1
            ).astype(np.uint8)


            # 사용자가 제공한 mask는
            # confidence를 모두 1로 설정

            masks_score = np.ones(
                len(masks),
                dtype=np.float32
            )


            # mask-conditioned inference 사용
            use_mask = True


        # ----------------------------------------------------
        # 6-2. 직접 mask는 없지만
        #      use_mask=True이고 SAM2가 있는 경우
        # ----------------------------------------------------

        elif use_mask and self.sam is not None:

            print("Running SAM to get mask from bbox...")


            # ================================================
            # SAM2 실행
            # ================================================
            #
            # Input:
            #
            # RGB image
            # +
            # Human bounding boxes
            #
            #           ↓
            #
            # SAM2
            #
            #           ↓
            #
            # Human masks

            masks, masks_score = self.sam.run_sam(
                img,
                boxes
            )


        # ----------------------------------------------------
        # 6-3. Mask를 사용하지 않는 경우
        # ----------------------------------------------------

        else:

            masks = None
            masks_score = None


        # ====================================================
        # 7. SAM 3D Body가 받을 batch 생성
        # ====================================================

        batch = prepare_batch(
            img,

            # body preprocessing
            self.transform,

            # Human bounding boxes
            boxes,

            # segmentation mask
            masks,

            # mask confidence
            masks_score
        )



        # ====================================================
        # 8. Batch를 GPU로 이동
        # ====================================================

        batch = recursive_to(
            batch,
            "cuda"
        )

        # 주의:
        # 여기서는 self.device가 아니라
        # "cuda" 문자열이 직접 지정되어 있음.
        #
        # 즉 현재 코드 자체는 사실상
        # GPU 사용을 전제로 작성된 부분임.


        # ====================================================
        # 9. SAM 3D Body 내부에 batch 초기화
        # ====================================================

        self.model._initialize_batch(batch)


        # ====================================================
        # 10. Camera Intrinsic 결정
        # ====================================================
        #
        # 우선순위:
        #
        # 1. 외부에서 cam_int가 직접 전달된 경우
        #       → 전달받은 Camera Intrinsic 사용
        #
        # 2. 이전 프레임에서 계산한 cached_cam_int가 있는 경우
        #       → 캐시된 Camera Intrinsic 재사용
        #
        # 3. 아직 Camera Intrinsic을 계산하지 않았고
        #    MoGe2 FOV estimator가 존재하는 경우
        #       → MoGe2를 사용하여 최초 1회 계산
        #
        # 4. 위 조건에 해당하지 않는 경우
        #       → 기존 batch 내부 Camera Intrinsic 사용
        #
        # ==========================================================================


        # --------------------------------------------------------------------------
        # 1. 사용자가 Camera Intrinsic을 직접 전달한 경우
        # --------------------------------------------------------------------------
        if cam_int is not None:

            print("Using provided camera intrinsics...")

            # cam_int를 현재 SAM 3D Body 입력 Tensor와
            # 동일한 device / dtype으로 이동한다.
            #
            # 예:
            #   CPU → CUDA
            #
            cam_int = cam_int.to(batch["img"])

            # SAM 3D Body의 batch 안에 Camera Intrinsic 저장
            batch["cam_int"] = cam_int.clone()


        # --------------------------------------------------------------------------
        # 2. 이전 프레임에서 계산한 Camera Intrinsic이 있는 경우
        # --------------------------------------------------------------------------
        elif self.cached_cam_int is not None:

            print("Using cached camera intrinsics...")

            # cached_cam_int는 VRAM 절약을 위해 CPU에 저장되어 있다.
            #
            # 현재 추론 프레임에서 사용할 때만
            # SAM 3D Body 입력 Tensor와 동일한 GPU로 이동한다.
            cam_int = self.cached_cam_int.to(batch["img"])

            # 현재 frame의 batch에서 사용
            batch["cam_int"] = cam_int.clone()


        # --------------------------------------------------------------------------
        # 3. 아직 Camera Intrinsic을 계산하지 않은 경우
        # --------------------------------------------------------------------------
        elif self.fov_estimator is not None:

            print("Running FOV estimator for the first frame...")

            # 원본 이미지를 가져온다.
            #
            # MoGe2는 이 이미지를 사용하여
            # focal length / camera intrinsic을 추정한다.
            input_image = batch["img_ori"][0].data

            # ----------------------------------------------------------------------
            # MoGe2 실행
            # ----------------------------------------------------------------------
            #
            # 영상 전체에서 최초 한 번만 실행된다.
            #
            cam_int = self.fov_estimator.get_cam_intrinsics(
                input_image
            )

            # SAM 3D Body의 현재 입력 Tensor와
            # 동일한 GPU / dtype으로 변환
            cam_int = cam_int.to(batch["img"])

            # ----------------------------------------------------------------------
            # Camera Intrinsic Cache 저장
            # ----------------------------------------------------------------------
            #
            # 그대로 GPU에 저장하면 영상이 처리되는 동안
            # GPU 메모리를 계속 차지하게 된다.
            #
            # intrinsic은 매우 작은 Tensor이지만,
            # 명확하게 CPU에 보관하도록 한다.
            #
            # detach()
            #   → autograd graph에서 분리
            #
            # cpu()
            #   → GPU → CPU 이동
            #

            
            # Camera Intrinsic을 CPU에 저장
            self.cached_cam_int = cam_int.detach().cpu()

            # 현재 첫 번째 프레임에서 사용할 Camera Intrinsic 저장
            batch["cam_int"] = cam_int.clone()

            # ----------------------------------------------------------------------
            # MoGe2 GPU 메모리 해제
            # ----------------------------------------------------------------------
            #
            # 고정 카메라 영상에서는 Camera Intrinsic을 최초 한 번만 계산하면 된다.
            # 따라서 첫 번째 계산 이후 MoGe2 모델을 GPU에 계속 둘 필요가 없다.
            #
            # MoGe2 모델을 CPU로 이동시켜 VRAM을 확보한다.
            #
            if hasattr(self.fov_estimator, "fov_estimator"):

                self.fov_estimator.fov_estimator.to("cpu")

                print(
                    "MoGe2 moved to CPU after "
                    "camera intrinsic estimation."
                )

            # MoGe2가 사용했던 CUDA cache 정리
            torch.cuda.empty_cache()


        # --------------------------------------------------------------------------
        # 4. FOV Estimator를 사용하지 않는 경우
        # --------------------------------------------------------------------------
        else:

            # SAM 3D Body에서 기존에 만들어진
            # 기본 Camera Intrinsic을 그대로 사용한다.
            cam_int = batch["cam_int"].clone()

        # ====================================================
        # 11. SAM 3D Body 실제 inference
        # ====================================================

        outputs = self.model.run_inference(
            # 원본 RGB image
            img,

            # bbox / mask / camera 정보 등이 들어있는 batch
            batch,

            # full / body / hand
            inference_type=inference_type,

            # hand image preprocessing
            transform_hand=self.transform_hand,

            # 손목 각도 threshold
            thresh_wrist_angle=self.thresh_wrist_angle,
        )


        # 여기서 실제 SAM 3D Body의
        # 3D Human Mesh Recovery가 수행됨.


        # ====================================================
        # 12. inference_type이 full인 경우 결과 분리
        # ====================================================

        if inference_type == "full":

            # full inference의 경우
            #
            # pose output뿐 아니라
            # 왼손/오른손 crop batch도 반환됨

            (
                pose_output,
                batch_lhand,
                batch_rhand,
                _,
                _
            ) = outputs


        else:

            pose_output = outputs


        # ====================================================
        # 13. MHR 결과 가져오기
        # ====================================================

        out = pose_output["mhr"]


        # GPU Tensor
        #     ↓
        # CPU Tensor

        out = recursive_to(
            out,
            "cpu"
        )


        # CPU Tensor
        #     ↓
        # numpy array

        out = recursive_to(
            out,
            "numpy"
        )


        # ====================================================
        # 14. 최종 출력 리스트 생성
        # ====================================================

        all_out = []


        # batch["img"]에 들어있는
        # 사람 수만큼 반복
        #
        # 즉 사람 한 명마다 결과 dictionary 하나 생성

        for idx in range(
            batch["img"].shape[1]
        ):


            all_out.append(
                {

                    # ----------------------------------------
                    # Detection 결과
                    # ----------------------------------------

                    "bbox":
                        batch["bbox"][0, idx]
                        .cpu()
                        .numpy(),


                    # ----------------------------------------
                    # Camera 관련 결과
                    # ----------------------------------------

                    "focal_length":
                        out["focal_length"][idx],


                    # ----------------------------------------
                    # 3D Keypoints
                    # ----------------------------------------

                    "pred_keypoints_3d":
                        out["pred_keypoints_3d"][idx],


                    # ----------------------------------------
                    # 2D Keypoints
                    # ----------------------------------------

                    "pred_keypoints_2d":
                        out["pred_keypoints_2d"][idx],


                    # ----------------------------------------
                    # 3D Mesh vertices
                    # ----------------------------------------
                    #
                    # 클라이밍 프로젝트에서
                    # 매우 중요한 데이터 중 하나

                    "pred_vertices":
                        out["pred_vertices"][idx],


                    # ----------------------------------------
                    # 추정된 camera translation
                    # ----------------------------------------

                    "pred_cam_t":
                        out["pred_cam_t"][idx],


                    # ----------------------------------------
                    # raw pose prediction
                    # ----------------------------------------

                    "pred_pose_raw":
                        out["pred_pose_raw"][idx],


                    # ----------------------------------------
                    # Body 전체의 global rotation
                    # ----------------------------------------

                    "global_rot":
                        out["global_rot"][idx],


                    # ----------------------------------------
                    # Body pose parameter
                    # ----------------------------------------

                    "body_pose_params":
                        out["body_pose"][idx],


                    # ----------------------------------------
                    # Hand pose parameter
                    # ----------------------------------------

                    "hand_pose_params":
                        out["hand"][idx],


                    # ----------------------------------------
                    # Body scale parameter
                    # ----------------------------------------

                    "scale_params":
                        out["scale"][idx],


                    # ----------------------------------------
                    # Body shape parameter
                    # ----------------------------------------

                    "shape_params":
                        out["shape"][idx],


                    # ----------------------------------------
                    # Face expression parameter
                    # ----------------------------------------

                    "expr_params":
                        out["face"][idx],


                    # ----------------------------------------
                    # 사용한 segmentation mask
                    # ----------------------------------------

                    "mask":
                        masks[idx]
                        if masks is not None
                        else None,


                    # ----------------------------------------
                    # 추정 joint coordinate
                    # ----------------------------------------

                    "pred_joint_coords":
                        out["pred_joint_coords"][idx],


                    # ----------------------------------------
                    # 각 joint의 global rotation
                    # ----------------------------------------

                    "pred_global_rots":
                        out["joint_global_rots"][idx],


                    # ----------------------------------------
                    # MHR 모델 내부 parameter
                    # ----------------------------------------

                    "mhr_model_params":
                        out["mhr_model_params"][idx],
                }
            )


            # =================================================
            # 15. full inference인 경우
            #     왼손/오른손 bbox도 결과에 추가
            # =================================================

            if inference_type == "full":


                # =============================================
                # Left Hand Bounding Box
                # =============================================

                all_out[-1]["lhand_bbox"] = np.array(
                    [

                        # x1
                        (
                            batch_lhand["bbox_center"]
                            .flatten(0, 1)[idx][0]
                            -
                            batch_lhand["bbox_scale"]
                            .flatten(0, 1)[idx][0] / 2
                        ).item(),


                        # y1
                        (
                            batch_lhand["bbox_center"]
                            .flatten(0, 1)[idx][1]
                            -
                            batch_lhand["bbox_scale"]
                            .flatten(0, 1)[idx][1] / 2
                        ).item(),


                        # x2
                        (
                            batch_lhand["bbox_center"]
                            .flatten(0, 1)[idx][0]
                            +
                            batch_lhand["bbox_scale"]
                            .flatten(0, 1)[idx][0] / 2
                        ).item(),


                        # y2
                        (
                            batch_lhand["bbox_center"]
                            .flatten(0, 1)[idx][1]
                            +
                            batch_lhand["bbox_scale"]
                            .flatten(0, 1)[idx][1] / 2
                        ).item(),
                    ]
                )


                # =============================================
                # Right Hand Bounding Box
                # =============================================

                all_out[-1]["rhand_bbox"] = np.array(
                    [

                        # x1
                        (
                            batch_rhand["bbox_center"]
                            .flatten(0, 1)[idx][0]
                            -
                            batch_rhand["bbox_scale"]
                            .flatten(0, 1)[idx][0] / 2
                        ).item(),


                        # y1
                        (
                            batch_rhand["bbox_center"]
                            .flatten(0, 1)[idx][1]
                            -
                            batch_rhand["bbox_scale"]
                            .flatten(0, 1)[idx][1] / 2
                        ).item(),


                        # x2
                        (
                            batch_rhand["bbox_center"]
                            .flatten(0, 1)[idx][0]
                            +
                            batch_rhand["bbox_scale"]
                            .flatten(0, 1)[idx][0] / 2
                        ).item(),


                        # y2
                        (
                            batch_rhand["bbox_center"]
                            .flatten(0, 1)[idx][1]
                            +
                            batch_rhand["bbox_scale"]
                            .flatten(0, 1)[idx][1] / 2
                        ).item(),
                    ]
                )


        # ====================================================
        # 16. 사람별 결과 반환
        # ====================================================

        return all_out