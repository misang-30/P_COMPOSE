"""
COMPOSE - SAM2 기반 반자동 Hold Map 추출기

목적
----
클라이밍 영상에서 선택한 한 프레임(map frame)을 기준으로 사용자가 홀드 내부를
클릭하면 SAM2가 해당 홀드의 segmentation mask를 생성합니다. 생성된 각 홀드는
고유 ID(H001, H002, ...), BBox, 중심점, 색상 그룹 정보를 가지며, 이후
2_Hold_Usage 모듈이 MHR70 2D keypoint와 비교할 수 있도록 원본 영상 픽셀 좌표계로
저장합니다.

전체 처리 흐름
--------------
1. --image 로 map frame을 입력받음
2. SAM2가 입력 이미지 embedding을 1회 생성
3. 사용자가 홀드 내부를 좌클릭
4. SAM2 point prompt로 여러 mask 후보 생성
5. 최고 score mask 선택 후 클릭한 connected component만 유지
6. mask에서 BBox / center / LAB 색상 descriptor 계산
7. LAB 거리 기반으로 유사 색상의 홀드를 자동 그룹화
8. 필요하면 우클릭 + 키보드/패널로 group을 수동 수정
9. S 키를 누르면 결과를 output/<video>/holdmap 구조로 저장

좌표계 원칙
-----------
- 모든 BBox, center, mask는 map_frame.png의 원본 이미지 픽셀 좌표를 기준으로 합니다.
- map_frame.png는 원본 영상 프레임을 resize/crop하지 않고 저장한 이미지를 사용해야 합니다.
- 따라서 SAM 3D Body의 MHR70 2D 좌표와 Hold Map을 같은 픽셀 좌표계에서 직접 비교할 수 있습니다.

저장 구조
---------
output/<video_name>/holdmap/
├── map_frame.png
├── hold_map.json
├── masks/
│   ├── H001.png
│   ├── H002.png
│   └── ...
├── bbox_layer.png
├── segmentation_layer.png
└── hold_map_preview.png

주요 조작
---------
- 좌클릭        : 새 Hold 생성
- 우클릭        : 기존 Hold 선택
- 1~9 / 0      : 선택 Hold를 G01~G10으로 이동
- N             : 선택 Hold를 새 그룹으로 이동
- D             : 선택 Hold 삭제
- U             : 마지막 Hold 삭제(Undo)
- R             : 전체 초기화
- G             : 그룹 정보 표시 ON/OFF
- S             : 결과 저장
- ESC           : 저장하지 않고 종료
"""

import os
import cv2
import json
import torch
import argparse
import tkinter as tk
import numpy as np

from tkinter import messagebox

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


# ============================================================
# 0. 실행 인자
#
# --image  : Hold Map 기준으로 사용할 원본 영상 프레임 이미지
# --output : 이 영상의 holdmap 결과를 저장할 폴더
#            예) output/selfClimb/holdmap
#
# 아래 3개 옵션은 Hold Usage 단계에서 영상과 Hold Map의 대응 관계를
# 추적하기 위한 metadata입니다. 아직 PyQt에서 값을 넘기지 않는 경우
# 생략해도 Hold Map 추출 자체는 정상 동작합니다.
#
# 예:
#
# python hold_multi_extractor.py \
#    --image ~/COMPOSE/_Compose_SAM/output/selfClimb/holdmap/map_frame.png \
#    --output ~/COMPOSE/_Compose_SAM/output/selfClimb/holdmap \
#     --source-video selfClimb.mp4 \
#     --source-frame-index 315 \
#     --timestamp-s 10.5
# ============================================================

parser = argparse.ArgumentParser(
    description="SAM2 기반 Climbing Hold Multi Extractor"
)

parser.add_argument(
    "--image",
    required=True,
    help="입력 클라이밍 벽 이미지 경로"
)

parser.add_argument(
    "--output",
    required=True,
    help="Hold Map 결과 저장 폴더 (예: output/selfClimb/holdmap)"
)

parser.add_argument(
    "--source-video",
    default=None,
    help="원본 영상 파일명 또는 경로 (선택)"
)

parser.add_argument(
    "--source-frame-index",
    type=int,
    default=None,
    help="map_frame.png가 추출된 원본 영상 frame index (선택)"
)

parser.add_argument(
    "--timestamp-s",
    type=float,
    default=None,
    help="map_frame.png의 원본 영상 timestamp, 초 단위 (선택)"
)
# [11/18 추가] (최강 / Claude) 대시보드가 창을 화면 오른쪽에 크게 띄우도록 위치·크기를 줄 수 있다.
# 주지 않으면 기존과 같다. 홀드 판정·저장 로직은 바꾸지 않았다.
parser.add_argument(
    "--window-geometry",
    default=None,
    help="창을 띄울 화면 영역 x,y,w,h (선택). 그림 비율을 유지한 채 이 영역에 가득 차게 띄운다"
)

args = parser.parse_args()


# ============================================================
# 1. 경로 설정
#
# 이 파일의 위치를 기준으로 third_party/sam2와 checkpoint를 찾습니다.
# OUTPUT_DIR은 최종적으로 output/<영상명>/holdmap 폴더가 됩니다.
# 개별 binary mask는 OUTPUT_DIR/masks 아래에 저장합니다.
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

SAM2_DIR = os.path.join(
    BASE_DIR,
    "third_party",
    "sam2"
)

CHECKPOINT = os.path.join(
    SAM2_DIR,
    "checkpoints",
    "sam2.1_hiera_base_plus.pt"
)

MODEL_CFG = (
    "configs/sam2.1/"
    "sam2.1_hiera_b+.yaml"
)

IMAGE_PATH = os.path.abspath(
    args.image
)

OUTPUT_DIR = os.path.abspath(
    args.output
)

SOURCE_VIDEO = (
    os.path.basename(args.source_video)
    if args.source_video
    else None
)

SOURCE_FRAME_INDEX = args.source_frame_index
TIMESTAMP_S = args.timestamp_s

MASK_DIR = os.path.join(
    OUTPUT_DIR,
    "masks"
)

MAP_FRAME_FILENAME = "map_frame.png"
MAP_FRAME_PATH = os.path.join(
    OUTPUT_DIR,
    MAP_FRAME_FILENAME
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

os.makedirs(
    MASK_DIR,
    exist_ok=True
)


# ============================================================
# 2. 자동 색상 그룹 설정
# ============================================================

GROUP_DISTANCE_THRESHOLD = 30.0

# 조명에 따른 밝기 차이 영향을 줄이기 위해
# LAB의 L 채널 영향 감소
LAB_L_WEIGHT = 0.60


# ============================================================
# 3. Mask 내부 색상 추출
# ============================================================

ERODE_KERNEL_SIZE = 5
ERODE_ITERATIONS = 1


# ============================================================
# 4. 저장 Layer 설정
# ============================================================

# Segmentation 투명도
# 0   = 완전 투명
# 255 = 완전 불투명
SEGMENTATION_ALPHA = 120

BBOX_ALPHA = 255
BBOX_THICKNESS = 2


# ============================================================
# 5. Control Panel 설정
# ============================================================

CONTROL_PANEL_WIDTH = 340

PANEL_BG_COLOR = (
    35,
    35,
    35
)

PANEL_TEXT_COLOR = (
    235,
    235,
    235
)

PANEL_SUBTEXT_COLOR = (
    180,
    180,
    180
)

PANEL_ACCENT_COLOR = (
    0,
    220,
    255
)


# ============================================================
# 6. Group 표시 색상
#
# 실제 Hold 색상이 아니라
# Group을 화면에서 구분하기 위한 색상
#
# OpenCV = BGR
# ============================================================

GROUP_DRAW_COLORS = [
    (255, 0, 0),       # G01
    (0, 0, 255),       # G02
    (0, 200, 0),       # G03
    (0, 165, 255),     # G04
    (255, 0, 255),     # G05
    (255, 255, 0),     # G06
    (180, 100, 0),     # G07
    (100, 0, 180),     # G08
    (0, 120, 255),     # G09
    (180, 180, 0),     # G10
    (200, 80, 120),
    (80, 180, 200),
]


# ============================================================
# 7. Device
# ============================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("===================================")
print("SAM2 Hold Multi Extractor")
print("===================================")

print(
    "Device     :",
    DEVICE
)

print(
    "Image      :",
    IMAGE_PATH
)

print(
    "Output     :",
    OUTPUT_DIR
)

print(
    "Checkpoint :",
    CHECKPOINT
)

if torch.cuda.is_available():

    print(
        "GPU        :",
        torch.cuda.get_device_name(0)
    )

print("===================================")


# ============================================================
# 8. 파일 존재 확인
# ============================================================

if not os.path.exists(
    CHECKPOINT
):

    raise FileNotFoundError(
        "SAM2 checkpoint를 찾을 수 없습니다:\n"
        f"{CHECKPOINT}"
    )


if not os.path.exists(
    IMAGE_PATH
):

    raise FileNotFoundError(
        "입력 이미지를 찾을 수 없습니다:\n"
        f"{IMAGE_PATH}"
    )


# ============================================================
# 9. SAM2 모델 로드
# ============================================================

print(
    "Loading SAM2..."
)

model = build_sam2(
    MODEL_CFG,
    CHECKPOINT,
    device=DEVICE
)

predictor = SAM2ImagePredictor(
    model
)

print(
    "SAM2 Model Load OK"
)


# ============================================================
# 10. 이미지 로드
# ============================================================

image_bgr = cv2.imread(
    IMAGE_PATH
)

if image_bgr is None:

    raise RuntimeError(
        "OpenCV가 이미지를 읽지 못했습니다:\n"
        f"{IMAGE_PATH}"
    )


image_rgb = cv2.cvtColor(
    image_bgr,
    cv2.COLOR_BGR2RGB
)

image_lab = cv2.cvtColor(
    image_bgr,
    cv2.COLOR_BGR2LAB
)

IMAGE_HEIGHT, IMAGE_WIDTH = (
    image_bgr.shape[:2]
)

print(
    "Image size:",
    IMAGE_WIDTH,
    "x",
    IMAGE_HEIGHT
)


# ============================================================
# 11. SAM2 Image Embedding
#
# 이미지는 최초 1회만 embedding
# 이후 Point Prompt만 변경
# ============================================================

print(
    "Creating SAM2 image embedding..."
)

with torch.inference_mode():

    predictor.set_image(
        image_rgb
    )

print(
    "Image embedding complete"
)


# ============================================================
# 12. 프로그램 상태
#
# holds         : 현재까지 생성된 모든 Hold 정보
# color_groups  : LAB descriptor 기반 색상 그룹 통계
# selected_hold_id : 우클릭으로 선택된 Hold ID
# show_group_info  : 우측 패널의 그룹 상세 표시 여부
# ============================================================

holds = []

color_groups = {}

selected_hold_id = None

show_group_info = False

panel_buttons = []

WINDOW_NAME = (
    "Hold Multi Extractor"
)


# ============================================================
# 13. Popup Dialog
# ============================================================

def create_dialog_root():

    root = tk.Tk()

    root.withdraw()

    root.attributes(
        "-topmost",
        True
    )

    return root


def show_extract_confirmation():

    root = create_dialog_root()

    result = messagebox.askyesno(
        title="홀드 추출",
        message="선택한 홀드를 추출하시겠습니까?",
        parent=root
    )

    root.destroy()

    return result


def show_extract_complete():

    root = create_dialog_root()

    messagebox.showinfo(
        title="추출 완료",
        message="추출 완료되었습니다.",
        parent=root
    )

    root.destroy()


def show_no_hold_warning():

    root = create_dialog_root()

    messagebox.showwarning(
        title="홀드 추출",
        message="추출할 홀드가 없습니다.",
        parent=root
    )

    root.destroy()


def show_save_error(
    error_message
):

    root = create_dialog_root()

    messagebox.showerror(
        title="추출 실패",
        message=(
            "홀드 추출 중 오류가 발생했습니다.\n\n"
            f"{error_message}"
        ),
        parent=root
    )

    root.destroy()


# ============================================================
# 14. Connected Component 후처리
#
# SAM2 결과에 여러 영역이 들어간 경우
# 사용자가 클릭한 Component만 유지
# ============================================================

def clean_mask_by_click(
    mask,
    click_x,
    click_y
):
    """SAM2 mask에서 사용자가 실제로 클릭한 connected component만 남깁니다.

    SAM2가 하나의 prompt에 대해 주변의 떨어진 영역까지 함께 mask로 잡는 경우가
    있으므로, 클릭 좌표가 속한 component를 최종 Hold mask로 사용합니다.
    클릭점이 mask 밖으로 빠진 예외 상황에서는 가장 큰 component를 사용합니다.
    """

    mask_bool = (
        mask > 0
    )

    mask_uint8 = (
        mask_bool.astype(
            np.uint8
        )
        * 255
    )

    (
        num_labels,
        labels,
        stats,
        centroids
    ) = cv2.connectedComponentsWithStats(
        mask_uint8,
        connectivity=8
    )

    click_x = int(
        np.clip(
            click_x,
            0,
            IMAGE_WIDTH - 1
        )
    )

    click_y = int(
        np.clip(
            click_y,
            0,
            IMAGE_HEIGHT - 1
        )
    )

    target_label = labels[
        click_y,
        click_x
    ]

    if target_label == 0:

        print(
            "[Warning] 클릭점이 "
            "SAM2 Mask 내부에 없습니다."
        )

        if num_labels <= 1:

            return mask_bool

        largest_label = (
            1
            + np.argmax(
                stats[
                    1:,
                    cv2.CC_STAT_AREA
                ]
            )
        )

        return (
            labels
            == largest_label
        )

    return (
        labels
        == target_label
    )


# ============================================================
# 15. Tight BBOX
# ============================================================

def calculate_bbox(
    mask
):
    """Binary Hold mask를 정확히 감싸는 tight BBox를 [x1, y1, x2, y2]로 반환합니다."""

    mask_uint8 = (
        mask.astype(
            np.uint8
        )
        * 255
    )

    if (
        cv2.countNonZero(
            mask_uint8
        )
        == 0
    ):

        return None

    x, y, w, h = cv2.boundingRect(
        mask_uint8
    )

    return [
        int(x),
        int(y),
        int(x + w),
        int(y + h)
    ]


# ============================================================
# 16. Hold Center
#
# 영상 Moment를 사용해
# Segmentation Mask의 중심점 계산
# ============================================================

def calculate_center(
    mask
):
    """영상 moment를 이용해 Hold mask의 면적 중심(centroid)을 계산합니다."""

    mask_uint8 = (
        mask.astype(
            np.uint8
        )
        * 255
    )

    moments = cv2.moments(
        mask_uint8
    )

    if moments[
        "m00"
    ] == 0:

        return None

    center_x = int(
        moments[
            "m10"
        ]
        / moments[
            "m00"
        ]
    )

    center_y = int(
        moments[
            "m01"
        ]
        / moments[
            "m00"
        ]
    )

    return [
        center_x,
        center_y
    ]


# ============================================================
# 17. Mask 내부 영역
#
# 벽 / 그림자 / 경계 오차 영향을 줄이기 위해
# Erosion 수행
# ============================================================

def get_inner_mask(
    mask
):
    """색상 추출 시 경계/벽 픽셀의 영향을 줄이기 위해 mask 내부를 erosion합니다.

    너무 작은 Hold는 erosion 후 영역이 사라질 수 있으므로, 면적이 지나치게
    줄어들면 원본 mask를 그대로 반환합니다.
    """

    mask_uint8 = (
        mask.astype(
            np.uint8
        )
        * 255
    )

    kernel = np.ones(
        (
            ERODE_KERNEL_SIZE,
            ERODE_KERNEL_SIZE
        ),
        dtype=np.uint8
    )

    eroded = cv2.erode(
        mask_uint8,
        kernel,
        iterations=ERODE_ITERATIONS
    )

    original_area = (
        cv2.countNonZero(
            mask_uint8
        )
    )

    eroded_area = (
        cv2.countNonZero(
            eroded
        )
    )

    if (
        eroded_area < 20
        or
        eroded_area
        < original_area * 0.20
    ):

        return mask

    return (
        eroded > 0
    )


# ============================================================
# 18. LAB Descriptor
#
# Hold 내부 대표 색상 특징
# ============================================================

def calculate_lab_descriptor(
    mask
):
    """Hold 내부 픽셀의 median LAB 값을 대표 색상 descriptor로 사용합니다."""

    inner_mask = get_inner_mask(
        mask
    )

    pixels = image_lab[
        inner_mask
    ]

    if len(
        pixels
    ) == 0:

        return None

    descriptor = np.median(
        pixels,
        axis=0
    ).astype(
        np.float32
    )

    return descriptor


# ============================================================
# 19. LAB Distance
# ============================================================

def calculate_lab_distance(
    lab1,
    lab2
):
    """두 Hold의 LAB descriptor 사이 거리를 계산합니다.

    조명 변화에 민감한 L(밝기) 채널에는 LAB_L_WEIGHT를 적용하고,
    a/b 색상 성분은 그대로 사용합니다.
    """

    dL = (
        float(
            lab1[0]
        )
        -
        float(
            lab2[0]
        )
    )

    da = (
        float(
            lab1[1]
        )
        -
        float(
            lab2[1]
        )
    )

    db = (
        float(
            lab1[2]
        )
        -
        float(
            lab2[2]
        )
    )

    distance = np.sqrt(
        (
            LAB_L_WEIGHT
            * dL
        ) ** 2
        + da ** 2
        + db ** 2
    )

    return float(
        distance
    )


# ============================================================
# 20. Group 번호
# ============================================================

def group_number(
    group_id
):

    try:

        return int(
            group_id[
                1:
            ]
        )

    except Exception:

        return 9999


# ============================================================
# 21. 다음 Group ID
# ============================================================

def get_next_group_id():

    if len(
        color_groups
    ) == 0:

        return "G01"

    numbers = [

        group_number(
            group_id
        )

        for group_id
        in color_groups.keys()
    ]

    return (
        f"G{max(numbers) + 1:02d}"
    )


# ============================================================
# 22. Group 통계 재계산
# ============================================================

def recompute_group_statistics():
    """현재 holds 전체를 기준으로 각 color group의 대표 LAB와 Hold 목록을 재계산합니다.

    Hold 삭제/그룹 수동 변경 후 그룹 통계가 오래된 상태로 남지 않도록 호출합니다.
    """

    global color_groups

    color_groups = {}

    for hold in holds:

        group_id = hold[
            "color_group"
        ]

        descriptor = np.array(
            hold[
                "lab_descriptor"
            ],
            dtype=np.float32
        )

        if (
            group_id
            not in color_groups
        ):

            color_groups[
                group_id
            ] = {

                "representative":
                    descriptor.copy(),

                "count":
                    1,

                "hold_ids":
                    [
                        hold[
                            "id"
                        ]
                    ]
            }

        else:

            group = (
                color_groups[
                    group_id
                ]
            )

            old_count = group[
                "count"
            ]

            group[
                "representative"
            ] = (
                (
                    group[
                        "representative"
                    ]
                    * old_count
                )
                + descriptor
            ) / (
                old_count
                + 1
            )

            group[
                "count"
            ] += 1

            group[
                "hold_ids"
            ].append(
                hold[
                    "id"
                ]
            )


# ============================================================
# 23. 자동 Group 지정
# ============================================================

def assign_color_group_auto(
    descriptor
):
    """새 Hold를 기존 LAB 그룹 중 가장 가까운 그룹에 자동 배정합니다.

    최소 거리가 GROUP_DISTANCE_THRESHOLD보다 크면 새로운 그룹을 생성합니다.
    """

    if len(
        color_groups
    ) == 0:

        return (
            "G01",
            0.0
        )

    best_group = None

    best_distance = float(
        "inf"
    )

    for (
        group_id,
        group
    ) in color_groups.items():

        distance = (
            calculate_lab_distance(
                descriptor,
                group[
                    "representative"
                ]
            )
        )

        if (
            distance
            < best_distance
        ):

            best_distance = distance

            best_group = (
                group_id
            )

    if (
        best_distance
        <= GROUP_DISTANCE_THRESHOLD
    ):

        return (
            best_group,
            best_distance
        )

    return (
        get_next_group_id(),
        best_distance
    )


# ============================================================
# 24. Group 표시 색
# ============================================================

def get_group_draw_color(
    group_id
):

    try:

        index = (
            int(
                group_id[
                    1:
                ]
            )
            - 1
        )

    except Exception:

        index = 0

    return (
        GROUP_DRAW_COLORS[
            index
            % len(
                GROUP_DRAW_COLORS
            )
        ]
    )


# ============================================================
# 25. Hold ID 검색
# ============================================================

def find_hold_by_id(
    hold_id
):

    for hold in holds:

        if (
            hold[
                "id"
            ]
            == hold_id
        ):

            return hold

    return None


# ============================================================
# 26. 위치로 Hold 검색
#
# 1순위: Mask
# 2순위: BBOX
# ============================================================

def find_hold_at_position(
    x,
    y
):
    """화면 좌표에서 Hold를 찾습니다. 정확한 mask hit를 우선하고 BBox를 보조로 사용합니다."""

    for hold in reversed(
        holds
    ):

        mask = (
            hold[
                "mask"
            ]
        )

        if (
            0 <= x < IMAGE_WIDTH
            and
            0 <= y < IMAGE_HEIGHT
            and
            mask[
                y,
                x
            ]
        ):

            return hold

    for hold in reversed(
        holds
    ):

        (
            x1,
            y1,
            x2,
            y2
        ) = hold[
            "bbox"
        ]

        if (
            x1 <= x <= x2
            and
            y1 <= y <= y2
        ):

            return hold

    return None


# ============================================================
# 27. 새로운 Hold 생성
# ============================================================

def segment_new_hold(
    click_x,
    click_y
):
    """좌클릭 한 번으로 새로운 Hold를 생성하는 핵심 함수입니다.

    처리 순서:
    1) 클릭점을 positive point prompt로 SAM2에 입력
    2) multimask 후보 중 score가 가장 높은 mask 선택
    3) 클릭한 connected component만 유지
    4) BBox / center / LAB descriptor 계산
    5) Hold ID와 자동 color group 부여
    6) holds 리스트에 등록 후 화면 갱신
    """

    print()
    print(
        "-----------------------------------"
    )

    print(
        "New Hold Click:",
        click_x,
        click_y
    )

    point_coords = np.array(
        [
            [
                click_x,
                click_y
            ]
        ],
        dtype=np.float32
    )

    point_labels = np.array(
        [1],
        dtype=np.int32
    )

    # --------------------------------------------------------
    # SAM2
    # --------------------------------------------------------

    with torch.inference_mode():

        (
            masks,
            scores,
            logits
        ) = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=None,
            multimask_output=True
        )

    print(
        "Candidate Scores:",
        [
            round(
                float(score),
                4
            )
            for score
            in scores
        ]
    )

    best_idx = int(
        np.argmax(
            scores
        )
    )

    raw_mask = masks[
        best_idx
    ]

    score = float(
        scores[
            best_idx
        ]
    )

    # --------------------------------------------------------
    # Connected Component
    # --------------------------------------------------------

    clean_mask = (
        clean_mask_by_click(
            raw_mask,
            click_x,
            click_y
        )
    )

    # --------------------------------------------------------
    # BBOX
    # --------------------------------------------------------

    bbox = calculate_bbox(
        clean_mask
    )

    if bbox is None:

        print(
            "[Failed] BBOX 생성 실패"
        )

        return

    # --------------------------------------------------------
    # Center
    # --------------------------------------------------------

    center = calculate_center(
        clean_mask
    )

    # --------------------------------------------------------
    # LAB Descriptor
    # --------------------------------------------------------

    descriptor = (
        calculate_lab_descriptor(
            clean_mask
        )
    )

    if descriptor is None:

        print(
            "[Failed] LAB Descriptor 생성 실패"
        )

        return

    # --------------------------------------------------------
    # Hold ID
    # --------------------------------------------------------

    if len(
        holds
    ) == 0:

        hold_number = 1

    else:

        existing_numbers = [

            int(
                hold[
                    "id"
                ][1:]
            )

            for hold
            in holds
        ]

        hold_number = (
            max(
                existing_numbers
            )
            + 1
        )

    hold_id = (
        f"H{hold_number:03d}"
    )

    # --------------------------------------------------------
    # 자동 Group
    # --------------------------------------------------------

    (
        group_id,
        group_distance
    ) = assign_color_group_auto(
        descriptor
    )

    # --------------------------------------------------------
    # Hold 정보
    # --------------------------------------------------------

    hold = {

        "id":
            hold_id,

        "click":
            [
                int(click_x),
                int(click_y)
            ],

        "bbox":
            bbox,

        "center":
            center,

        "score":
            score,

        "lab_descriptor":
            descriptor.tolist(),

        "color_group":
            group_id,

        "group_distance":
            float(
                group_distance
            ),

        "manual_group":
            False,

        "problem_group":
            None,

        "mask":
            clean_mask
    }

    holds.append(
        hold
    )

    recompute_group_statistics()

    print(
        "ID             :",
        hold_id
    )

    print(
        "SAM2 Score     :",
        round(
            score,
            4
        )
    )

    print(
        "LAB            :",
        [
            round(
                float(value),
                1
            )

            for value
            in descriptor
        ]
    )

    print(
        "Auto Group     :",
        group_id
    )

    print(
        "Group Distance :",
        round(
            group_distance,
            2
        )
    )

    print(
        "BBOX           :",
        bbox
    )

    print(
        "Center         :",
        center
    )

    update_display()


# ============================================================
# 28. Hold 선택
# ============================================================

def select_hold(
    x,
    y
):

    global selected_hold_id

    hold = find_hold_at_position(
        x,
        y
    )

    if hold is None:

        selected_hold_id = None

        print(
            "Hold 선택 해제"
        )

    else:

        selected_hold_id = (
            hold[
                "id"
            ]
        )

        print()
        print(
            "Selected:",
            selected_hold_id,
            hold[
                "color_group"
            ]
        )

    update_display()


# ============================================================
# 29. 선택 Hold 그룹 변경
# ============================================================

def move_selected_hold_to_group(
    target_group
):

    if (
        selected_hold_id
        is None
    ):

        print(
            "먼저 우클릭으로 "
            "Hold를 선택하세요."
        )

        return

    hold = find_hold_by_id(
        selected_hold_id
    )

    if hold is None:

        return

    old_group = hold[
        "color_group"
    ]

    hold[
        "color_group"
    ] = target_group

    hold[
        "manual_group"
    ] = True

    recompute_group_statistics()

    print()
    print(
        f"{selected_hold_id}: "
        f"{old_group} -> "
        f"{target_group}"
    )

    update_display()


# ============================================================
# 30. 새로운 Group
# ============================================================

def move_selected_hold_to_new_group():

    if (
        selected_hold_id
        is None
    ):

        print(
            "먼저 우클릭으로 "
            "Hold를 선택하세요."
        )

        return

    new_group = (
        get_next_group_id()
    )

    move_selected_hold_to_group(
        new_group
    )


# ============================================================
# 31. 선택 Hold 삭제
# ============================================================

def delete_selected_hold():

    global selected_hold_id

    if (
        selected_hold_id
        is None
    ):

        print(
            "먼저 우클릭으로 "
            "Hold를 선택하세요."
        )

        return

    delete_index = None

    for (
        i,
        hold
    ) in enumerate(
        holds
    ):

        if (
            hold[
                "id"
            ]
            == selected_hold_id
        ):

            delete_index = i

            break

    if delete_index is None:

        return

    removed = holds.pop(
        delete_index
    )

    print(
        "Deleted:",
        removed[
            "id"
        ]
    )

    selected_hold_id = None

    recompute_group_statistics()

    update_display()


# ============================================================
# 32. Undo
# ============================================================

def undo_last_hold():

    global selected_hold_id

    if len(
        holds
    ) == 0:

        print(
            "삭제할 Hold가 없습니다."
        )

        return

    removed = holds.pop()

    print(
        "Deleted:",
        removed[
            "id"
        ]
    )

    if (
        selected_hold_id
        == removed[
            "id"
        ]
    ):

        selected_hold_id = None

    recompute_group_statistics()

    update_display()


# ============================================================
# 33. Reset
# ============================================================

def reset_all():

    global selected_hold_id

    holds.clear()

    color_groups.clear()

    selected_hold_id = None

    print(
        "All Holds Reset"
    )

    update_display()


# ============================================================
# 34. Group 정보 출력
# ============================================================

def print_group_info():

    print()
    print(
        "==================================="
    )

    print(
        "Color Groups"
    )

    print(
        "==================================="
    )

    if len(
        color_groups
    ) == 0:

        print(
            "등록된 그룹 없음"
        )

        return

    sorted_groups = sorted(
        color_groups.items(),
        key=lambda item:
            group_number(
                item[0]
            )
    )

    for (
        group_id,
        group
    ) in sorted_groups:

        print()

        print(
            group_id,
            ":",
            group[
                "hold_ids"
            ]
        )

        print(
            "Representative LAB:",
            [
                round(
                    float(value),
                    1
                )

                for value
                in group[
                    "representative"
                ]
            ]
        )

    print(
        "==================================="
    )


# ============================================================
# 35. Group Info ON/OFF
# ============================================================

def toggle_group_info():

    global show_group_info

    show_group_info = (
        not show_group_info
    )

    print(
        "Group Info:",
        (
            "ON"
            if show_group_info
            else "OFF"
        )
    )

    print_group_info()

    update_display()


# ============================================================
# 36. BBOX Transparent Layer
# ============================================================

def create_bbox_transparent_layer():
    """PyQt overlay용 RGBA BBox layer를 원본 이미지와 동일한 해상도로 생성합니다."""

    layer = np.zeros(
        (
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
            4
        ),
        dtype=np.uint8
    )

    for hold in holds:

        (
            x1,
            y1,
            x2,
            y2
        ) = hold[
            "bbox"
        ]

        hold_id = hold[
            "id"
        ]

        group_id = hold[
            "color_group"
        ]

        draw_color = (
            get_group_draw_color(
                group_id
            )
        )

        bgra_color = (
            int(
                draw_color[0]
            ),
            int(
                draw_color[1]
            ),
            int(
                draw_color[2]
            ),
            BBOX_ALPHA
        )

        cv2.rectangle(
            layer,
            (
                x1,
                y1
            ),
            (
                x2,
                y2
            ),
            bgra_color,
            BBOX_THICKNESS
        )

        label = (
            f"{hold_id} "
            f"[{group_id}]"
        )

        if hold[
            "manual_group"
        ]:

            label += "*"

        cv2.putText(
            layer,
            label,
            (
                x1,
                max(
                    18,
                    y1 - 6
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            bgra_color,
            2,
            cv2.LINE_AA
        )

    return layer


# ============================================================
# 37. Segmentation Transparent Layer
# ============================================================

def create_segmentation_transparent_layer():
    """PyQt overlay용 RGBA segmentation layer를 원본 이미지와 동일한 해상도로 생성합니다."""

    layer = np.zeros(
        (
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
            4
        ),
        dtype=np.uint8
    )

    for hold in holds:

        mask = hold[
            "mask"
        ]

        group_id = hold[
            "color_group"
        ]

        draw_color = (
            get_group_draw_color(
                group_id
            )
        )

        layer[
            mask,
            0
        ] = draw_color[0]

        layer[
            mask,
            1
        ] = draw_color[1]

        layer[
            mask,
            2
        ] = draw_color[2]

        layer[
            mask,
            3
        ] = (
            SEGMENTATION_ALPHA
        )

    return layer


# ============================================================
# 38. Control Panel
# ============================================================

def create_control_panel():

    global panel_buttons

    panel_buttons = []

    panel = np.full(
        (
            IMAGE_HEIGHT,
            CONTROL_PANEL_WIDTH,
            3
        ),
        PANEL_BG_COLOR,
        dtype=np.uint8
    )

    x = 20
    y = 38


    # --------------------------------------------------------
    # Title
    # --------------------------------------------------------

    cv2.putText(
        panel,
        "Hold Multi Extractor",
        (
            x,
            y
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        PANEL_ACCENT_COLOR,
        2,
        cv2.LINE_AA
    )

    y += 25

    cv2.line(
        panel,
        (
            x,
            y
        ),
        (
            CONTROL_PANEL_WIDTH - 20,
            y
        ),
        (
            90,
            90,
            90
        ),
        1
    )

    y += 33


    # --------------------------------------------------------
    # Mouse
    # --------------------------------------------------------

    cv2.putText(
        panel,
        "Mouse",
        (
            x,
            y
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.57,
        PANEL_TEXT_COLOR,
        2,
        cv2.LINE_AA
    )

    y += 25

    mouse_lines = [
        "Left Click  : Add Hold",
        "Right Click : Select Hold",
    ]

    for line in mouse_lines:

        cv2.putText(
            panel,
            line,
            (
                x,
                y
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            PANEL_SUBTEXT_COLOR,
            1,
            cv2.LINE_AA
        )

        y += 22

    y += 13


    # --------------------------------------------------------
    # Group Edit
    # --------------------------------------------------------

    cv2.putText(
        panel,
        "Group Edit",
        (
            x,
            y
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.57,
        PANEL_TEXT_COLOR,
        2,
        cv2.LINE_AA
    )

    y += 18


    button_width = 85
    button_height = 31
    gap_x = 10
    gap_y = 8

    start_x = 20
    start_y = (
        y + 10
    )


    # --------------------------------------------------------
    # G01 ~ G10
    # --------------------------------------------------------

    for i in range(
        10
    ):

        group_id = (
            f"G{i + 1:02d}"
        )

        row = (
            i // 3
        )

        col = (
            i % 3
        )

        bx1 = (
            start_x
            + col
            * (
                button_width
                + gap_x
            )
        )

        by1 = (
            start_y
            + row
            * (
                button_height
                + gap_y
            )
        )

        bx2 = (
            bx1
            + button_width
        )

        by2 = (
            by1
            + button_height
        )

        group_color = (
            get_group_draw_color(
                group_id
            )
        )

        is_selected_group = False

        if (
            selected_hold_id
            is not None
        ):

            selected = (
                find_hold_by_id(
                    selected_hold_id
                )
            )

            if (
                selected
                is not None
                and
                selected[
                    "color_group"
                ]
                == group_id
            ):

                is_selected_group = True


        if is_selected_group:

            cv2.rectangle(
                panel,
                (
                    bx1,
                    by1
                ),
                (
                    bx2,
                    by2
                ),
                group_color,
                -1
            )

            text_color = (
                255,
                255,
                255
            )

        else:

            cv2.rectangle(
                panel,
                (
                    bx1,
                    by1
                ),
                (
                    bx2,
                    by2
                ),
                group_color,
                2
            )

            text_color = (
                group_color
            )


        cv2.putText(
            panel,
            group_id,
            (
                bx1 + 20,
                by1 + 21
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            text_color,
            1,
            cv2.LINE_AA
        )

        panel_buttons.append(
            {
                "type":
                    "group",

                "group":
                    group_id,

                "rect":
                    (
                        IMAGE_WIDTH
                        + bx1,

                        by1,

                        IMAGE_WIDTH
                        + bx2,

                        by2
                    )
            }
        )


    y = (
        start_y
        + 4
        * (
            button_height
            + gap_y
        )
        + 3
    )


    # --------------------------------------------------------
    # NEW GROUP
    # --------------------------------------------------------

    bx1 = 20
    by1 = y

    bx2 = (
        CONTROL_PANEL_WIDTH
        - 20
    )

    by2 = (
        y + 34
    )


    cv2.rectangle(
        panel,
        (
            bx1,
            by1
        ),
        (
            bx2,
            by2
        ),
        PANEL_ACCENT_COLOR,
        2
    )


    cv2.putText(
        panel,
        "NEW GROUP",
        (
            bx1 + 80,
            by1 + 23
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.49,
        PANEL_ACCENT_COLOR,
        1,
        cv2.LINE_AA
    )


    panel_buttons.append(
        {
            "type":
                "new_group",

            "rect":
                (
                    IMAGE_WIDTH
                    + bx1,

                    by1,

                    IMAGE_WIDTH
                    + bx2,

                    by2
                )
        }
    )


    y += 52


    # --------------------------------------------------------
    # Keyboard
    # --------------------------------------------------------

    cv2.putText(
        panel,
        "Keyboard",
        (
            x,
            y
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.57,
        PANEL_TEXT_COLOR,
        2,
        cv2.LINE_AA
    )

    y += 24


    keyboard_lines = [
        "1-9,0 : Change Group",
        "N     : New Group",
        "D     : Delete Selected",
        "U     : Undo",
        "R     : Reset",
        "G     : Group Info ON/OFF",
        "S     : Extract / Save",
        "ESC   : Exit",
    ]


    for line in keyboard_lines:

        cv2.putText(
            panel,
            line,
            (
                x,
                y
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            PANEL_SUBTEXT_COLOR,
            1,
            cv2.LINE_AA
        )

        y += 20


    y += 6


    # --------------------------------------------------------
    # Status
    # --------------------------------------------------------

    cv2.line(
        panel,
        (
            x,
            y
        ),
        (
            CONTROL_PANEL_WIDTH - 20,
            y
        ),
        (
            90,
            90,
            90
        ),
        1
    )

    y += 27


    cv2.putText(
        panel,
        "Status",
        (
            x,
            y
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.57,
        PANEL_TEXT_COLOR,
        2,
        cv2.LINE_AA
    )

    y += 25


    status_lines = [
        f"Holds   : {len(holds)}",
        f"Groups  : {len(color_groups)}",
    ]


    if (
        selected_hold_id
        is None
    ):

        status_lines.append(
            "Selected: None"
        )

    else:

        selected = (
            find_hold_by_id(
                selected_hold_id
            )
        )

        if selected is not None:

            status_lines.append(
                f"Selected: "
                f"{selected_hold_id}"
            )

            status_lines.append(
                f"Group   : "
                f"{selected['color_group']}"
            )

            status_lines.append(
                "Mode    : Manual"
                if selected[
                    "manual_group"
                ]
                else
                "Mode    : Auto"
            )


    for line in status_lines:

        if (
            y
            > IMAGE_HEIGHT - 20
        ):

            break

        cv2.putText(
            panel,
            line,
            (
                x,
                y
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            PANEL_SUBTEXT_COLOR,
            1,
            cv2.LINE_AA
        )

        y += 22


    # --------------------------------------------------------
    # Group Information
    # --------------------------------------------------------

    if (
        show_group_info
        and
        len(
            color_groups
        ) > 0
    ):

        y += 8

        if (
            y
            < IMAGE_HEIGHT - 25
        ):

            cv2.putText(
                panel,
                "Group Information",
                (
                    x,
                    y
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                PANEL_TEXT_COLOR,
                2,
                cv2.LINE_AA
            )

            y += 23


            sorted_groups = sorted(
                color_groups.items(),
                key=lambda item:
                    group_number(
                        item[0]
                    )
            )


            for (
                group_id,
                group
            ) in sorted_groups:

                if (
                    y
                    > IMAGE_HEIGHT - 15
                ):

                    break

                draw_color = (
                    get_group_draw_color(
                        group_id
                    )
                )

                text = (
                    f"{group_id}: "
                    f"{len(group['hold_ids'])} holds"
                )

                cv2.putText(
                    panel,
                    text,
                    (
                        x,
                        y
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.39,
                    draw_color,
                    1,
                    cv2.LINE_AA
                )

                y += 19


    return panel


# ============================================================
# 39. Panel 클릭
# ============================================================

def handle_panel_click(
    x,
    y
):

    for button in panel_buttons:

        (
            x1,
            y1,
            x2,
            y2
        ) = button[
            "rect"
        ]

        if (
            x1 <= x <= x2
            and
            y1 <= y <= y2
        ):

            if (
                button[
                    "type"
                ]
                == "group"
            ):

                move_selected_hold_to_group(
                    button[
                        "group"
                    ]
                )

                return True


            if (
                button[
                    "type"
                ]
                == "new_group"
            ):

                move_selected_hold_to_new_group()

                return True

    return False


# ============================================================
# 40. Display Image
# ============================================================

def create_display_image(
    show_control_panel=True,
    show_selection=True
):
    """현재 Hold 상태를 원본 이미지 위에 그려 OpenCV 작업 화면/preview를 만듭니다.

    이 함수의 이미지는 사람이 확인하기 위한 시각화용이며, 실제 Hold Usage 계산은
    hold_map.json과 masks/*.png의 원본 픽셀 좌표를 사용합니다.
    """

    result = (
        image_bgr.copy()
    )


    for hold in holds:

        mask = hold[
            "mask"
        ]

        bbox = hold[
            "bbox"
        ]

        hold_id = hold[
            "id"
        ]

        group_id = hold[
            "color_group"
        ]

        center = hold[
            "center"
        ]

        draw_color = (
            get_group_draw_color(
                group_id
            )
        )


        # ----------------------------------------------------
        # Segmentation Overlay
        # ----------------------------------------------------

        overlay = (
            result.copy()
        )

        overlay[
            mask
        ] = draw_color


        result = cv2.addWeighted(
            result,
            0.80,
            overlay,
            0.20,
            0
        )


        # ----------------------------------------------------
        # BBOX
        # ----------------------------------------------------

        (
            x1,
            y1,
            x2,
            y2
        ) = bbox


        thickness = (
            BBOX_THICKNESS
        )


        if (
            show_selection
            and
            hold_id
            == selected_hold_id
        ):

            cv2.rectangle(
                result,
                (
                    max(
                        0,
                        x1 - 3
                    ),
                    max(
                        0,
                        y1 - 3
                    )
                ),
                (
                    min(
                        IMAGE_WIDTH - 1,
                        x2 + 3
                    ),
                    min(
                        IMAGE_HEIGHT - 1,
                        y2 + 3
                    )
                ),
                (
                    255,
                    255,
                    255
                ),
                3
            )

            thickness = 3


        cv2.rectangle(
            result,
            (
                x1,
                y1
            ),
            (
                x2,
                y2
            ),
            draw_color,
            thickness
        )


        # ----------------------------------------------------
        # Label
        # ----------------------------------------------------

        label = (
            f"{hold_id} "
            f"[{group_id}]"
        )

        if (
            hold[
                "manual_group"
            ]
        ):

            label += "*"


        cv2.putText(
            result,
            label,
            (
                x1,
                max(
                    18,
                    y1 - 6
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            draw_color,
            2,
            cv2.LINE_AA
        )


        # ----------------------------------------------------
        # Center
        # ----------------------------------------------------

        if center is not None:

            cv2.circle(
                result,
                (
                    center[0],
                    center[1]
                ),
                4,
                (
                    0,
                    0,
                    255
                ),
                -1
            )


    # --------------------------------------------------------
    # Control Panel
    # --------------------------------------------------------

    if show_control_panel:

        panel = (
            create_control_panel()
        )

        result = np.hstack(
            (
                result,
                panel
            )
        )

    return result


# ============================================================
# 41. Display Update
# ============================================================

def update_display():

    result = (
        create_display_image(
            show_control_panel=True,
            show_selection=True
        )
    )

    cv2.imshow(
        WINDOW_NAME,
        result
    )


# ============================================================
# 42. Hold Map 저장
# ============================================================

def save_hold_map():
    """현재 Hold Map 전체를 COMPOSE 표준 output 구조로 저장합니다.

    저장 파일:
      map_frame.png            : Hold Map 기준 원본 프레임
      hold_map.json            : Hold ID/BBox/center/mask/group + metadata
      masks/Hxxx.png           : Hold별 binary mask
      bbox_layer.png           : PyQt용 투명 BBox layer
      segmentation_layer.png   : PyQt용 투명 mask layer
      hold_map_preview.png     : 사람이 확인하기 위한 최종 preview

    JSON 내부 mask 경로는 OUTPUT_DIR 기준 상대경로(masks/H001.png)로 기록하므로
    프로젝트 폴더를 이동해도 그대로 사용할 수 있습니다.
    """

    if len(
        holds
    ) == 0:

        print(
            "저장할 Hold가 없습니다."
        )

        return False


    json_holds = []


    # ========================================================
    # 기준 Frame 저장
    #
    # Hold Map의 모든 2D 좌표는 이 map_frame.png의
    # 원본 영상 pixel 좌표계를 기준으로 합니다.
    # 입력 이미지가 이미 map_frame.png인 경우에는 덮어쓰지 않습니다.
    # ========================================================

    if (
        os.path.abspath(IMAGE_PATH)
        != os.path.abspath(MAP_FRAME_PATH)
    ):

        if not cv2.imwrite(
            MAP_FRAME_PATH,
            image_bgr
        ):

            raise RuntimeError(
                f"Map frame 저장 실패: {MAP_FRAME_PATH}"
            )


    # ========================================================
    # Hold별 Binary Mask 저장
    #
    # 흰색(255) = 해당 Hold 영역, 검정(0) = 배경
    # Hold Usage에서는 이 mask와 MHR70 fingertip/toe의 2D 위치를
    # 비교해 실제 Hold 내부/근처에 있는지 판단할 수 있습니다.
    # ========================================================

    for hold in holds:

        hold_id = (
            hold[
                "id"
            ]
        )

        mask_filename = (
            f"{hold_id}.png"
        )

        mask_path = os.path.join(
            MASK_DIR,
            mask_filename
        )

        mask_image = (
            hold[
                "mask"
            ].astype(
                np.uint8
            )
            * 255
        )

        if not cv2.imwrite(
            mask_path,
            mask_image
        ):

            raise RuntimeError(
                f"Mask 저장 실패: {mask_path}"
            )


        json_holds.append(
            {
                "id":
                    hold[
                        "id"
                    ],

                "bbox":
                    hold[
                        "bbox"
                    ],

                "center":
                    hold[
                        "center"
                    ],

                "score":
                    hold[
                        "score"
                    ],

                "lab_descriptor":
                    [
                        round(
                            float(value),
                            3
                        )

                        for value
                        in hold[
                            "lab_descriptor"
                        ]
                    ],

                "color_group":
                    hold[
                        "color_group"
                    ],

                "group_distance":
                    round(
                        float(
                            hold[
                                "group_distance"
                            ]
                        ),
                        3
                    ),

                "manual_group":
                    hold[
                        "manual_group"
                    ],

                "problem_group":
                    hold[
                        "problem_group"
                    ],

                "mask":
                    (
                        "masks/"
                        f"{mask_filename}"
                    )
            }
        )


    # ========================================================
    # Group JSON
    # ========================================================

    json_groups = {}


    sorted_groups = sorted(
        color_groups.items(),
        key=lambda item:
            group_number(
                item[0]
            )
    )


    for (
        group_id,
        group
    ) in sorted_groups:

        json_groups[
            group_id
        ] = {

            "hold_ids":
                group[
                    "hold_ids"
                ],

            "representative_lab":
                [
                    round(
                        float(value),
                        3
                    )

                    for value
                    in group[
                        "representative"
                    ]
                ]
        }


    preview_filename = (
        "hold_map_preview.png"
    )

    bbox_layer_filename = (
        "bbox_layer.png"
    )

    segmentation_layer_filename = (
        "segmentation_layer.png"
    )


    # ========================================================
    # hold_map.json 생성
    #
    # 좌표계와 원본 영상 정보까지 함께 저장해 두면 이후 Hold Usage 단계에서
    # "이 Hold Map이 어떤 영상/프레임 기준인지" 검증할 수 있습니다.
    # ========================================================

    json_data = {

        "source_video":
            SOURCE_VIDEO,

        "source_frame_index":
            SOURCE_FRAME_INDEX,

        "timestamp_s":
            TIMESTAMP_S,

        "coordinate_space":
            "original_video_pixel",

        "map_frame":
            MAP_FRAME_FILENAME,

        "width":
            IMAGE_WIDTH,

        "height":
            IMAGE_HEIGHT,

        "hold_count":
            len(
                holds
            ),

        "group_count":
            len(
                color_groups
            ),

        "group_distance_threshold":
            GROUP_DISTANCE_THRESHOLD,

        "preview":
            preview_filename,

        "bbox_layer":
            bbox_layer_filename,

        "segmentation_layer":
            segmentation_layer_filename,

        "color_groups":
            json_groups,

        "holds":
            json_holds
    }


    json_path = os.path.join(
        OUTPUT_DIR,
        "hold_map.json"
    )


    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            json_data,
            file,
            indent=4,
            ensure_ascii=False
        )


    # ========================================================
    # Preview 저장
    #
    # 사람이 결과를 확인하기 위한 이미지입니다. 분석 알고리즘의 입력으로는
    # preview가 아니라 hold_map.json과 개별 binary mask를 사용합니다.
    # ========================================================

    preview = (
        create_display_image(
            show_control_panel=False,
            show_selection=False
        )
    )

    preview_path = os.path.join(
        OUTPUT_DIR,
        preview_filename
    )

    if not cv2.imwrite(
        preview_path,
        preview
    ):

        raise RuntimeError(
            f"Preview 저장 실패: {preview_path}"
        )


    # ========================================================
    # BBOX Transparent Layer
    # ========================================================

    bbox_layer = (
        create_bbox_transparent_layer()
    )

    bbox_layer_path = os.path.join(
        OUTPUT_DIR,
        bbox_layer_filename
    )

    if not cv2.imwrite(
        bbox_layer_path,
        bbox_layer
    ):

        raise RuntimeError(
            f"BBOX Layer 저장 실패: "
            f"{bbox_layer_path}"
        )


    # ========================================================
    # Segmentation Transparent Layer
    # ========================================================

    segmentation_layer = (
        create_segmentation_transparent_layer()
    )

    segmentation_layer_path = os.path.join(
        OUTPUT_DIR,
        segmentation_layer_filename
    )

    if not cv2.imwrite(
        segmentation_layer_path,
        segmentation_layer
    ):

        raise RuntimeError(
            f"Segmentation Layer 저장 실패: "
            f"{segmentation_layer_path}"
        )


    print()
    print(
        "==================================="
    )

    print(
        "Hold Map Saved"
    )

    print(
        "==================================="
    )

    print(
        "Holds         :",
        len(
            holds
        )
    )

    print(
        "Groups        :",
        len(
            color_groups
        )
    )

    print(
        "Output        :",
        OUTPUT_DIR
    )

    print(
        "JSON          :",
        json_path
    )

    print(
        "Map Frame     :",
        MAP_FRAME_PATH
    )

    print(
        "Preview       :",
        preview_path
    )

    print(
        "BBOX Layer    :",
        bbox_layer_path
    )

    print(
        "Segment Layer :",
        segmentation_layer_path
    )

    print(
        "==================================="
    )

    return True


# ============================================================
# 43. Mouse Callback
# ============================================================

def mouse_callback(
    event,
    x,
    y,
    flags,
    param
):
    """OpenCV 창의 마우스 입력을 이미지 영역과 우측 control panel로 분기합니다."""

    # --------------------------------------------------------
    # Control Panel
    # --------------------------------------------------------

    if (
        x >= IMAGE_WIDTH
    ):

        if (
            event
            == cv2.EVENT_LBUTTONDOWN
        ):

            handle_panel_click(
                x,
                y
            )

        return


    # --------------------------------------------------------
    # Image 영역
    # --------------------------------------------------------

    # 좌클릭
    if (
        event
        == cv2.EVENT_LBUTTONDOWN
    ):

        segment_new_hold(
            x,
            y
        )


    # 우클릭
    elif (
        event
        == cv2.EVENT_RBUTTONDOWN
    ):

        select_hold(
            x,
            y
        )


# ============================================================
# 44. OpenCV Window
# ============================================================

window_flags = (
    cv2.WINDOW_NORMAL
)

if hasattr(
    cv2,
    "WINDOW_GUI_NORMAL"
):

    window_flags |= (
        cv2.WINDOW_GUI_NORMAL
    )


cv2.namedWindow(
    WINDOW_NAME,
    window_flags
)

cv2.setMouseCallback(
    WINDOW_NAME,
    mouse_callback
)

update_display()


# [11/18 추가] (최강 / Claude) --window-geometry 가 있으면 그 영역에 맞춰 크게 띄움 (그림 + 패널 비율 유지)
if args.window_geometry:

    try:

        gx, gy, gw, gh = [int(float(v)) for v in args.window_geometry.split(",")]

        disp_w, disp_h = IMAGE_WIDTH + CONTROL_PANEL_WIDTH, IMAGE_HEIGHT

        scale = min(gw / disp_w, gh / disp_h)

        cv2.resizeWindow(WINDOW_NAME, max(1, int(disp_w * scale)), max(1, int(disp_h * scale)))

        cv2.moveWindow(WINDOW_NAME, gx, gy)

    except Exception as exc:

        print("[Warning] --window-geometry 적용 실패:", exc)


# ============================================================
# 45. Console 사용법
# ============================================================

print()
print(
    "==================================="
)

print(
    "Hold Multi Extractor"
)

print(
    "==================================="
)

print(
    "좌클릭 : 새로운 Hold 생성"
)

print(
    "우클릭 : Hold 선택"
)

print()

print(
    "1 ~ 9 : 선택 Hold -> G01 ~ G09"
)

print(
    "0     : 선택 Hold -> G10"
)

print(
    "N     : 선택 Hold -> 새 Group"
)

print(
    "D     : 선택 Hold 삭제"
)

print()

print(
    "U     : 마지막 Hold 삭제"
)

print(
    "G     : Group 정보 ON/OFF"
)

print(
    "S     : 추출 확인 후 저장"
)

print(
    "R     : 전체 초기화"
)

print(
    "ESC   : 저장하지 않고 종료"
)

print()

print(
    "Output:"
)

print(
    OUTPUT_DIR
)

print(
    "==================================="
)


# ============================================================
# 46. Main Loop
# ============================================================

while True:

    raw_key = cv2.waitKeyEx(
        20
    )

    if raw_key == -1:

        # 사용자가 창의 X 버튼으로 닫은 경우
        if (
            cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_VISIBLE
            )
            < 1
        ):

            break

        continue


    key = (
        raw_key
        & 0xFF
    )


    # ========================================================
    # ESC
    # ========================================================

    if key == 27:

        break


    # ========================================================
    # G01 ~ G09
    # ========================================================

    elif (
        ord("1")
        <= key
        <= ord("9")
    ):

        number = (
            key
            - ord("0")
        )

        target_group = (
            f"G{number:02d}"
        )

        move_selected_hold_to_group(
            target_group
        )


    # ========================================================
    # G10
    # ========================================================

    elif key == ord(
        "0"
    ):

        move_selected_hold_to_group(
            "G10"
        )


    # ========================================================
    # New Group
    # ========================================================

    elif key in (
        ord("n"),
        ord("N")
    ):

        move_selected_hold_to_new_group()


    # ========================================================
    # Delete
    # ========================================================

    elif key in (
        ord("d"),
        ord("D")
    ):

        delete_selected_hold()


    # ========================================================
    # Undo
    # ========================================================

    elif key in (
        ord("u"),
        ord("U")
    ):

        undo_last_hold()


    # ========================================================
    # Reset
    # ========================================================

    elif key in (
        ord("r"),
        ord("R")
    ):

        reset_all()


    # ========================================================
    # Group Info
    # ========================================================

    elif key in (
        ord("g"),
        ord("G")
    ):

        toggle_group_info()


    # ========================================================
    # S
    #
    # 1. 추출 여부 확인
    # 2. 예 → 저장
    # 3. 완료 Dialog
    # 4. 확인 → 프로그램 종료
    # ========================================================

    elif key in (
        ord("s"),
        ord("S")
    ):

        # ----------------------------------------------------
        # Hold가 없을 경우
        # ----------------------------------------------------

        if len(
            holds
        ) == 0:

            show_no_hold_warning()

            continue


        # ----------------------------------------------------
        # 확인 Dialog
        # ----------------------------------------------------

        confirmed = (
            show_extract_confirmation()
        )


        # ----------------------------------------------------
        # 아니오
        # ----------------------------------------------------

        if not confirmed:

            print(
                "Hold 추출 취소"
            )

            continue


        # ----------------------------------------------------
        # 예 → 저장
        # ----------------------------------------------------

        try:

            success = (
                save_hold_map()
            )

        except Exception as error:

            print(
                "[ERROR] Hold Map 저장 실패:"
            )

            print(
                error
            )

            show_save_error(
                str(
                    error
                )
            )

            continue


        # ----------------------------------------------------
        # 완료
        # ----------------------------------------------------

        if success:

            show_extract_complete()

            # 완료창에서 확인 누른 후
            # 프로그램 종료
            break


# ============================================================
# 47. 종료
# ============================================================

cv2.destroyAllWindows()

print(
    "Program End"
)