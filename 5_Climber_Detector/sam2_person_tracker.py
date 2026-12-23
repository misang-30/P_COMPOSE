
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
""" 사용법
python sam2_person_tracker.py \
  --video /home/jshin/COMPOSE/_Compose_SAM/input/selfClimb.mp4 \
  --output /home/jshin/COMPOSE/_Compose_SAM/output/selfClimb \
  --chunk-size 400 \
  --frame-step 1 \
  --debug-every 25
  --max-frames 200 (옵션)
"""


"""
COMPOSE - SAM2 Climber BBox Tracker

기능
----
1. 첫 프레임에서 사람 BBox를 한 번만 선택
2. SAM2 기반 사람 Trackingㅉ
3. 일정 프레임 단위로 Tracking 구간 분할
4. 이전 구간의 마지막 Mask를 다음 구간으로 전달
5. 모든 원본 프레임의 BBox를 JSON으로 저장
6. 디버깅용 BBox 오버레이 JPG 저장

출력
----
--output으로 지정한 영상별 폴더 안에
climberBBox 폴더를 자동으로 생성한다.

예시:
output/TheWayUp/p7_orange/
    ├── climberBBox/
    │   ├── p7_orange_bbox.json
    │   └── p7_orange_bbox_debug/
    │       ├── 000000.jpg
    │       ├── 000025.jpg
    │       └── ...
    ├── coordinates/
    ├── holdmap/
    └── hold_usage/

MP4 영상과 Mask PNG는 저장하지 않는다.

--frame-step N:
N프레임마다 SAM2를 실행한다.
건너뛴 프레임은 BBox를 선형 보간한다.

권장 설정:
--chunk-size 400
--frame-step 1
--debug-every 25
"""

import argparse
import contextlib
import gc
import json
import shutil
import sys
import tempfile

from pathlib import Path

import cv2
import numpy as np
import torch


# ============================================================
# 경로 설정
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

SAM2_ROOT = (
    PROJECT_ROOT
    / "1_HoldMap"
    / "third_party"
    / "sam2"
)

DEFAULT_CHECKPOINT = (
    SAM2_ROOT
    / "checkpoints"
    / "sam2.1_hiera_base_plus.pt"
)

DEFAULT_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"

OBJECT_ID = 1


# ============================================================
# 실행 인자
# ============================================================

def parse_args():

    p = argparse.ArgumentParser(
        description="COMPOSE SAM2 Climber BBox Tracking"
    )

    p.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Input video"
    )

    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Sequence output directory"
    )

    p.add_argument(
        "--chunk-size",
        type=int,
        default=400,
        help="Frames per chunk including overlap"
    )

    p.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="SAM2 inference every N frames"
    )

    p.add_argument(
        "--debug-every",
        type=int,
        default=25,
        help="Save debug JPG every N tracked frames"
    )

    p.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum original frames, 0 = all"
    )

    p.add_argument(
        "--bbox",
        nargs=4,
        type=int,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Initial BBox without GUI selection"
    )

    p.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT
    )

    p.add_argument(
        "--config",
        default=DEFAULT_CONFIG
    )

    p.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda"
    )

    p.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto"
    )

    p.add_argument(
        "--jpeg-quality",
        type=int,
        default=90
    )

    p.add_argument(
        "--debug-quality",
        type=int,
        default=88
    )

    args = p.parse_args()

    if args.chunk_size < 2:
        p.error("--chunk-size must be >= 2")

    if args.frame_step < 1:
        p.error("--frame-step must be >= 1")

    if args.debug_every < 0:
        p.error("--debug-every must be >= 0")

    if args.max_frames < 0:
        p.error("--max-frames must be >= 0")

    if not 1 <= args.jpeg_quality <= 100:
        p.error("--jpeg-quality must be 1..100")

    if not 1 <= args.debug_quality <= 100:
        p.error("--debug-quality must be 1..100")

    return args


# ============================================================
# 출력 경로 생성
# ============================================================

def get_output_paths(output, video_path):

    output = Path(output).expanduser().resolve()

    video_name = Path(video_path).stem

    # --output에는 영상별 출력 폴더를 지정한다.
    # climberBBox가 없는 경우 자동으로 붙인다.

    if output.name == "climberBBox":
        climber_dir = output
    else:
        climber_dir = output / "climberBBox"

    json_path = (
        climber_dir
        / f"{video_name}_bbox.json"
    )

    debug_dir = (
        climber_dir
        / f"{video_name}_bbox_debug"
    )

    return json_path, debug_dir


# ============================================================
# BBox 검증
# ============================================================

def validate_bbox(bbox, width, height):

    x1, y1, x2, y2 = map(int, bbox)

    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))

    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width))

    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height))

    if x2 - x1 < 5 or y2 - y1 < 5:
        raise ValueError(
            f"Invalid BBox: {[x1, y1, x2, y2]}"
        )

    return [x1, y1, x2, y2]


# ============================================================
# 초기 Climber BBox 선택
# ============================================================

def select_initial_bbox(frame):

    height, width = frame.shape[:2]

    scale = min(
        1.0,
        1050.0 / width,
        820.0 / height
    )

    display_size = (
        max(1, round(width * scale)),
        max(1, round(height * scale))
    )

    preview = cv2.resize(
        frame,
        display_size
    )

    window_name = "COMPOSE - Select Climber BBox"

    selection = {
        "start": None,
        "end": None,
        "dragging": False,
        "box": None
    }

    def on_mouse(event, x, y, flags, userdata):

        x = max(0, min(x, display_size[0] - 1))
        y = max(0, min(y, display_size[1] - 1))

        if event == cv2.EVENT_LBUTTONDOWN:

            selection.update(
                start=(x, y),
                end=(x, y),
                dragging=True,
                box=None
            )

        elif event == cv2.EVENT_MOUSEMOVE:

            if selection["dragging"]:
                selection["end"] = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:

            if selection["dragging"]:

                selection["end"] = (x, y)
                selection["dragging"] = False

                selection["box"] = (
                    *selection["start"],
                    *selection["end"]
                )

    print()
    print("======================================")
    print("CLIMBER BBOX SELECTION")
    print("======================================")
    print("Left Drag : Select Climber")
    print("ENTER     : Start Tracking")
    print("R         : Reset")
    print("ESC       : Cancel")
    print("======================================")

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        window_name,
        *display_size
    )

    cv2.setMouseCallback(
        window_name,
        on_mouse
    )

    try:

        while True:

            canvas = preview.copy()

            box = selection["box"]

            if selection["dragging"]:
                box = (
                    *selection["start"],
                    *selection["end"]
                )

            if box is not None:

                cv2.rectangle(
                    canvas,
                    box[:2],
                    box[2:],
                    (0, 255, 0),
                    2
                )

            cv2.putText(
                canvas,
                "Drag | Enter | R | Esc",
                (
                    10,
                    max(23, display_size[1] - 12)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.imshow(
                window_name,
                canvas
            )

            key = cv2.waitKey(30) & 0xFF

            if key in (10, 13):

                if selection["box"] is None:
                    print("[BBox] Select climber first")
                    continue

                bbox = validate_bbox(
                    [
                        round(v / scale)
                        for v in selection["box"]
                    ],
                    width,
                    height
                )

                print(f"[BBox] Selected: {bbox}")

                return bbox

            if key in (ord("r"), ord("R")):

                selection.update(
                    start=None,
                    end=None,
                    dragging=False,
                    box=None
                )

            if key == 27:

                raise KeyboardInterrupt(
                    "BBox selection cancelled"
                )

            if cv2.getWindowProperty(
                window_name,
                cv2.WND_PROP_VISIBLE
            ) < 1:

                raise KeyboardInterrupt(
                    "BBox selection window closed"
                )

    finally:

        cv2.destroyWindow(window_name)


# ============================================================
# CUDA Precision
# ============================================================

def make_amp_context(precision, device):

    if device != "cuda" or precision == "fp32":

        return contextlib.nullcontext(), "fp32"

    if precision == "auto":

        precision = (
            "bf16"
            if torch.cuda.is_bf16_supported()
            else "fp16"
        )

    dtype = (
        torch.bfloat16
        if precision == "bf16"
        else torch.float16
    )

    return (
        torch.autocast(
            device_type="cuda",
            dtype=dtype
        ),
        precision
    )


# ============================================================
# SAM2 Mask → NumPy
# ============================================================

def sam2_mask_to_numpy(logits, object_ids):

    ids = [
        int(obj_id)
        for obj_id in object_ids
    ]

    if OBJECT_ID not in ids:

        raise RuntimeError(
            f"SAM2 did not return object ID "
            f"{OBJECT_ID}: {ids}"
        )

    selected = logits[
        ids.index(OBJECT_ID),
        0
    ]

    mask = (
        (selected > 0)
        .detach()
        .to("cpu")
        .numpy()
        .astype(np.uint8)
    )

    return mask


# ============================================================
# Mask → BBox
# ============================================================

def mask_to_bbox(mask):

    ys, xs = np.nonzero(mask)

    if len(xs) == 0:
        return None

    # xyxy
    # x2, y2는 exclusive 좌표

    return [
        int(xs.min()),
        int(ys.min()),
        int(xs.max()) + 1,
        int(ys.max()) + 1
    ]


# ============================================================
# 디버깅 이미지 저장
# ============================================================

def save_debug_image(
    input_jpg,
    output_jpg,
    bbox,
    frame_idx,
    chunk_id,
    quality
):

    image = cv2.imread(
        str(input_jpg),
        cv2.IMREAD_COLOR
    )

    if image is None:

        raise OSError(
            f"Cannot open debug frame: {input_jpg}"
        )

    if bbox is not None:

        x1, y1, x2, y2 = bbox

        cv2.rectangle(
            image,
            (x1, y1),
            (x2 - 1, y2 - 1),
            (0, 255, 255),
            2
        )

        cv2.putText(
            image,
            "Climber",
            (x1, max(25, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

    else:

        cv2.putText(
            image,
            "CLIMBER NOT FOUND",
            (15, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

    cv2.putText(
        image,
        f"Frame {frame_idx:06d} | Chunk {chunk_id:03d}",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    success = cv2.imwrite(
        str(output_jpg),
        image,
        [cv2.IMWRITE_JPEG_QUALITY, quality]
    )

    if not success:

        raise OSError(
            f"Cannot write debug image: {output_jpg}"
        )


# ============================================================
# JSON 저장
# ============================================================

def save_json(json_path, data):

    # 임시 JSON 작성 후 실제 파일 교체

    tmp_path = json_path.with_name(
        json_path.name + ".tmp"
    )

    with open(
        tmp_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )

    tmp_path.replace(json_path)


# ============================================================
# Frame Data
# ============================================================

def make_entry(
    frame_idx,
    fps,
    bbox,
    source
):

    return {
        "frame_idx": int(frame_idx),
        "time_seconds": round(frame_idx / fps, 6),
        "bbox_xyxy": bbox,
        "source": source
    }


# ============================================================
# BBox 보간
# ============================================================

def interpolate_bbox(
    bbox_a,
    bbox_b,
    ratio
):

    if bbox_a is None or bbox_b is None:
        return None

    return [
        int(round(a + (b - a) * ratio))
        for a, b in zip(bbox_a, bbox_b)
    ]


# ============================================================
# SAM2 Result 추가
# ============================================================

def append_sam2_result(
    meta,
    original_idx,
    bbox
):

    rows = meta["frames"]

    if rows:

        previous = rows[-1]
        from_idx = previous["frame_idx"]

        if original_idx <= from_idx:

            raise ValueError(
                f"Out-of-order frame: "
                f"{from_idx} -> {original_idx}"
            )

        # SAM2가 처리하지 않은 중간 프레임 보간

        for missing in range(
            from_idx + 1,
            original_idx
        ):

            estimated = interpolate_bbox(
                previous["bbox_xyxy"],
                bbox,
                (missing - from_idx)
                / (original_idx - from_idx)
            )

            source = (
                "interpolated"
                if estimated is not None
                else "unavailable"
            )

            rows.append(
                make_entry(
                    missing,
                    meta["fps"],
                    estimated,
                    source
                )
            )

    rows.append(
        make_entry(
            original_idx,
            meta["fps"],
            bbox,
            "sam2"
        )
    )

    meta["tracked_frames"] += 1
    meta["processed_frames"] = len(rows)


# ============================================================
# 마지막 프레임 보정
# ============================================================

def append_trailing_frames(
    meta,
    last_idx
):

    rows = meta["frames"]

    if not rows:
        return

    previous = rows[-1]
    bbox = previous["bbox_xyxy"]

    for original_idx in range(
        previous["frame_idx"] + 1,
        last_idx + 1
    ):

        source = (
            "held_previous"
            if bbox is not None
            else "unavailable"
        )

        rows.append(
            make_entry(
                original_idx,
                meta["fps"],
                bbox,
                source
            )
        )

    meta["processed_frames"] = len(rows)


# ============================================================
# 임시 JPEG 저장
# ============================================================

def write_jpeg(path, image, quality):

    success = cv2.imwrite(
        str(path),
        image,
        [cv2.IMWRITE_JPEG_QUALITY, quality]
    )

    if not success:

        raise OSError(
            f"Cannot write temporary JPEG: {path}"
        )


# ============================================================
# GPU 메모리 출력
# ============================================================

def print_memory(device):

    if device == "cuda":

        used = (
            torch.cuda.memory_allocated()
            / (1024 ** 3)
        )

        reserved = (
            torch.cuda.memory_reserved()
            / (1024 ** 3)
        )

        print(
            f"[GPU] allocated={used:.2f}GiB, "
            f"reserved={reserved:.2f}GiB"
        )


# ============================================================
# Chunk Tracking
# ============================================================

def run_chunk(
    predictor,
    chunk_dir,
    frame_ids,
    chunk_id,
    initial_bbox,
    previous_mask,
    meta,
    debug_dir,
    args
):

    state = None
    mask_logits = None
    last_mask = None
    new_count = 0

    print()
    print("======================================")
    print(f"CHUNK {chunk_id:03d}")
    print("======================================")
    print(
        f"Original frames: "
        f"{frame_ids[0]} ~ {frame_ids[-1]}"
    )
    print(f"Tracked frames: {len(frame_ids)}")

    try:

        # ----------------------------------------------------
        # 구간별 SAM2 상태 생성
        # ----------------------------------------------------

        state = predictor.init_state(
            video_path=str(chunk_dir),
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
            async_loading_frames=False
        )

        # ----------------------------------------------------
        # 첫 Chunk는 BBox 입력
        # 이후 Chunk는 이전 Mask 입력
        # ----------------------------------------------------

        if previous_mask is None:

            print("[SAM2] Initial BBox prompt")

            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=OBJECT_ID,
                box=np.asarray(
                    initial_bbox,
                    dtype=np.float32
                )
            )

        else:

            if not np.any(previous_mask):

                raise RuntimeError(
                    "Previous chunk ended with empty Mask"
                )

            print("[SAM2] Previous Mask prompt")

            predictor.add_new_mask(
                inference_state=state,
                frame_idx=0,
                obj_id=OBJECT_ID,
                mask=(previous_mask > 0)
            )

        # ----------------------------------------------------
        # SAM2 Tracking
        # ----------------------------------------------------

        for (
            local_idx,
            object_ids,
            mask_logits
        ) in predictor.propagate_in_video(state):

            local_idx = int(local_idx)

            if not 0 <= local_idx < len(frame_ids):

                raise RuntimeError(
                    f"Invalid SAM2 frame: {local_idx}"
                )

            mask = sam2_mask_to_numpy(
                mask_logits,
                object_ids
            )

            last_mask = mask

            # 다음 Chunk의 첫 프레임은
            # 이전 Chunk의 마지막 프레임과 동일함
            # 따라서 중복 저장하지 않는다.

            if chunk_id > 0 and local_idx == 0:
                continue

            original_idx = frame_ids[local_idx]

            bbox = mask_to_bbox(mask)

            append_sam2_result(
                meta,
                original_idx,
                bbox
            )

            new_count += 1

            # ------------------------------------------------
            # 디버깅 이미지
            # ------------------------------------------------

            if args.debug_every:

                if (
                    (meta["tracked_frames"] - 1)
                    % args.debug_every == 0
                ):

                    save_debug_image(
                        chunk_dir / f"{local_idx:05d}.jpg",
                        debug_dir / f"{original_idx:06d}.jpg",
                        bbox,
                        original_idx,
                        chunk_id,
                        args.debug_quality
                    )

            # ------------------------------------------------
            # 진행 상황 출력
            # ------------------------------------------------

            if (
                new_count % 25 == 0
                or local_idx == len(frame_ids) - 1
            ):

                print(
                    f"[Tracking] "
                    f"Frame={original_idx:06d} "
                    f"BBox={bbox}"
                )

        # ----------------------------------------------------
        # 마지막 Mask 저장
        # ----------------------------------------------------

        if last_mask is None:

            raise RuntimeError(
                f"No SAM2 output in Chunk {chunk_id}"
            )

        if not np.any(last_mask):

            raise RuntimeError(
                f"Empty final Mask in Chunk {chunk_id}"
            )

        print(
            f"[Chunk {chunk_id:03d}] "
            f"Saved {new_count} BBoxes"
        )

        return last_mask

    finally:

        # ----------------------------------------------------
        # RAM / VRAM 정리
        # ----------------------------------------------------

        mask_logits = None

        if state is not None:

            predictor.reset_state(state)
            state.clear()
            del state

        gc.collect()

        if args.device == "cuda":
            torch.cuda.empty_cache()

        print_memory(args.device)


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()

    video_path = (
        args.video
        .expanduser()
        .resolve()
    )

    checkpoint = (
        args.checkpoint
        .expanduser()
        .resolve()
    )

    # --------------------------------------------------------
    # 최종 출력 경로 생성
    # --------------------------------------------------------

    json_path, debug_dir = get_output_paths(
        args.output,
        video_path
    )

    # --------------------------------------------------------
    # 경로 검사
    # --------------------------------------------------------

    if not video_path.is_file():

        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if not SAM2_ROOT.is_dir():

        raise FileNotFoundError(
            f"SAM2 repo not found: {SAM2_ROOT}"
        )

    if not checkpoint.is_file():

        raise FileNotFoundError(
            f"SAM2 checkpoint not found: {checkpoint}"
        )

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError(
            "CUDA is not available"
        )

    # --------------------------------------------------------
    # 영상 읽기
    # --------------------------------------------------------

    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():

        raise OSError(
            f"Cannot open video: {video_path}"
        )

    try:

        fps = float(
            capture.get(cv2.CAP_PROP_FPS)
        )

        total_frames = int(
            capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        if not np.isfinite(fps) or fps <= 0:

            raise RuntimeError(
                "Invalid video FPS"
            )

        ok, first_frame = capture.read()

        if not ok:

            raise RuntimeError(
                "Input video has no readable frames"
            )

        height, width = first_frame.shape[:2]

        # ----------------------------------------------------
        # 최초 BBox 선택
        # ----------------------------------------------------

        if args.bbox:

            initial_bbox = validate_bbox(
                args.bbox,
                width,
                height
            )

        else:

            initial_bbox = select_initial_bbox(
                first_frame
            )

        # ----------------------------------------------------
        # 정보 출력
        # ----------------------------------------------------

        print()
        print("======================================")
        print("COMPOSE SAM2 CLIMBER TRACKER")
        print("======================================")

        print(f"Video      : {video_path}")
        print(f"Resolution : {width} x {height}")
        print(f"FPS        : {fps:.3f}")
        print(f"Frames     : {total_frames}")
        print(f"Chunk Size : {args.chunk_size}")
        print(f"Frame Step : {args.frame_step}")
        print(f"Debug Every: {args.debug_every}")
        print(f"JSON       : {json_path}")
        print(f"Debug      : {debug_dir}")

        print("======================================")

        # ----------------------------------------------------
        # SAM2 모델 로딩
        # ----------------------------------------------------

        sys.path.insert(
            0,
            str(SAM2_ROOT)
        )

        from sam2.build_sam import (
            build_sam2_video_predictor
        )

        print("[SAM2] Loading model...")

        predictor = build_sam2_video_predictor(
            config_file=args.config,
            ckpt_path=str(checkpoint),
            device=args.device
        )

        print("[SAM2] Predictor ready")

        # ----------------------------------------------------
        # 출력 폴더 생성
        # ----------------------------------------------------

        json_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if args.debug_every:

            debug_dir.mkdir(
                parents=True,
                exist_ok=True
            )

        # ----------------------------------------------------
        # JSON 데이터 구조
        # ----------------------------------------------------

        meta = {
            "source_video": str(video_path),
            "fps": fps,
            "width": width,
            "height": height,
            "reported_frames": total_frames,
            "model": "sam2.1_hiera_base_plus",
            "chunk_size": args.chunk_size,
            "frame_step": args.frame_step,
            "initial_bbox_xyxy": initial_bbox,

            "bbox_format": (
                "xyxy; x2 and y2 are exclusive pixel bounds"
            ),

            "source_labels": {
                "sam2": "Actual SAM2 prediction",
                "interpolated": "Linear interpolation",
                "held_previous": "Previous BBox",
                "unavailable": "No valid BBox"
            },

            "status": "incomplete",
            "tracked_frames": 0,
            "processed_frames": 0,
            "frames": []
        }

        save_json(
            json_path,
            meta
        )

        # ----------------------------------------------------
        # Precision 설정
        # ----------------------------------------------------

        amp, precision = make_amp_context(
            args.precision,
            args.device
        )

        print(f"[Precision] {precision}")

        # ----------------------------------------------------
        # Chunk 초기 변수
        # ----------------------------------------------------

        next_source_idx = 1
        chunk_id = 0

        overlap_frame = first_frame
        overlap_index = 0

        previous_mask = None

        limit = (
            args.max_frames
            if args.max_frames
            else None
        )

        # ----------------------------------------------------
        # Chunk 단위 Tracking
        # ----------------------------------------------------

        with tempfile.TemporaryDirectory(
            prefix="compose_sam2_bbox_"
        ) as tmp_root:

            with torch.inference_mode(), amp:

                while True:

                    chunk_dir = (
                        Path(tmp_root)
                        / f"chunk_{chunk_id:04d}"
                    )

                    chunk_dir.mkdir()

                    # 이전 구간의 마지막 프레임을
                    # 새로운 구간의 첫 프레임으로 사용

                    write_jpeg(
                        chunk_dir / "00000.jpg",
                        overlap_frame,
                        args.jpeg_quality
                    )

                    frame_ids = [
                        overlap_index
                    ]

                    last_frame = overlap_frame
                    reached_end = False

                    # ----------------------------------------
                    # 현재 Chunk 프레임 추출
                    # ----------------------------------------

                    while len(frame_ids) < args.chunk_size:

                        if (
                            limit is not None
                            and next_source_idx >= limit
                        ):

                            reached_end = True
                            break

                        ok, frame = capture.read()

                        if not ok:

                            reached_end = True
                            break

                        original_idx = next_source_idx

                        next_source_idx += 1

                        if (
                            original_idx
                            % args.frame_step != 0
                        ):
                            continue

                        local_idx = len(frame_ids)

                        write_jpeg(
                            chunk_dir
                            / f"{local_idx:05d}.jpg",
                            frame,
                            args.jpeg_quality
                        )

                        frame_ids.append(
                            original_idx
                        )

                        last_frame = frame

                    # ----------------------------------------
                    # 새로운 프레임이 없는 경우
                    # ----------------------------------------

                    if (
                        chunk_id > 0
                        and len(frame_ids) == 1
                    ):

                        shutil.rmtree(
                            chunk_dir
                        )

                        break

                    # ----------------------------------------
                    # SAM2 Tracking
                    # ----------------------------------------

                    previous_mask = run_chunk(
                        predictor=predictor,
                        chunk_dir=chunk_dir,
                        frame_ids=frame_ids,
                        chunk_id=chunk_id,
                        initial_bbox=initial_bbox,
                        previous_mask=previous_mask,
                        meta=meta,
                        debug_dir=debug_dir,
                        args=args
                    )

                    # ----------------------------------------
                    # Chunk 종료 후 JSON 저장
                    # ----------------------------------------

                    save_json(
                        json_path,
                        meta
                    )

                    # 임시 JPEG 정리

                    shutil.rmtree(
                        chunk_dir
                    )

                    if reached_end:
                        break

                    overlap_frame = last_frame
                    overlap_index = frame_ids[-1]

                    chunk_id += 1

        # ----------------------------------------------------
        # 마지막 미처리 프레임 처리
        # ----------------------------------------------------

        append_trailing_frames(
            meta,
            next_source_idx - 1
        )

        meta["status"] = "complete"

        save_json(
            json_path,
            meta
        )

        print()
        print("======================================")
        print("SAM2 CLIMBER TRACKING COMPLETE")
        print("======================================")

        print(
            f"Original Frames : "
            f"{meta['processed_frames']}"
        )

        print(
            f"SAM2 Frames     : "
            f"{meta['tracked_frames']}"
        )

        print(
            f"JSON            : {json_path}"
        )

        if args.debug_every:

            print(
                f"Debug Images    : {debug_dir}"
            )

        print("======================================")

    finally:

        capture.release()
        cv2.destroyAllWindows()


# ============================================================
# 실행
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print()
        print("[CANCELLED] User cancelled")

        sys.exit(130)

    except torch.cuda.OutOfMemoryError:

        print()
        print("[CUDA OOM]")
        print("GPU memory insufficient")
        print("Try smaller --chunk-size")
        print("Incomplete JSON may remain")

        sys.exit(2)

    except Exception as exc:

        print()
        print(
            f"[ERROR] "
            f"{type(exc).__name__}: {exc}"
        )

        raise