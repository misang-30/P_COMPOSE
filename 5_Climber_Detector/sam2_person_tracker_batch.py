#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
COMPOSE - AscendMotion Batch Climber BBox Tracker

동작 순서
---------
1. input/AscendMotion 폴더의 모든 MP4 검색
2. 모든 영상의 첫 프레임을 순서대로 표시
3. 사용자가 각 영상의 Climber BBox 선택
4. 선택한 BBox를 bbox_selections.json에 저장
5. 모든 BBox 선택이 끝나면 SAM2 추적 시작
6. 기존 climberBBox 결과가 있으면 삭제 후 새로 생성
7. 모든 영상을 순차적으로 처리

폴더 예시
---------

_Compose_SAM/
├── input/
│   └── AscendMotion/
│       ├── am_20240927_WJY_001.mp4
│       ├── am_20240927_WJY_002.mp4
│       └── ...
│
├── output/
│   └── AscendMotion/
│
└── 5_Climber_Detector/
    ├── sam2_person_tracker.py
    └── sam2_person_tracker_batch.py


실행 예시
---------

프로젝트 루트에서:

python 5_Climber_Detector/sam2_person_tracker_batch.py

또는 직접 경로 지정:

python 5_Climber_Detector/sam2_person_tracker_batch.py \
    --input-dir input/AscendMotion \
    --output-root output/AscendMotion \
    --chunk-size 400 \
    --frame-step 1 \
    --debug-every 25
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2


# ============================================================
# 경로
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DEFAULT_INPUT_DIR = (
    PROJECT_ROOT
    / "input"
    / "AscendMotion"
)

DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "output"
    / "AscendMotion"
)

DEFAULT_TRACKER = (
    SCRIPT_DIR
    / "sam2_person_tracker.py"
)


# ============================================================
# 실행 인자
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "COMPOSE AscendMotion "
            "Batch SAM2 Climber BBox Tracker"
        )
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=(
            "Input MP4 directory "
            "(default: input/AscendMotion)"
        )
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=(
            "Output root directory "
            "(default: output/AscendMotion)"
        )
    )

    parser.add_argument(
        "--tracker",
        type=Path,
        default=DEFAULT_TRACKER,
        help=(
            "Path to sam2_person_tracker.py"
        )
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=400,
        help="SAM2 chunk size"
    )

    parser.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="SAM2 inference every N frames"
    )

    parser.add_argument(
        "--debug-every",
        type=int,
        default=25,
        help=(
            "Save debug image every N "
            "tracked frames. 0 = disable"
        )
    )

    parser.add_argument(
        "--device",
        choices=[
            "cuda",
            "cpu"
        ],
        default="cuda"
    )

    parser.add_argument(
        "--precision",
        choices=[
            "auto",
            "bf16",
            "fp16",
            "fp32"
        ],
        default="auto"
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help=(
            "Maximum frames per video. "
            "0 = all frames"
        )
    )

    args = parser.parse_args()

    if args.chunk_size < 2:

        parser.error(
            "--chunk-size must be >= 2"
        )

    if args.frame_step < 1:

        parser.error(
            "--frame-step must be >= 1"
        )

    if args.debug_every < 0:

        parser.error(
            "--debug-every must be >= 0"
        )

    if args.max_frames < 0:

        parser.error(
            "--max-frames must be >= 0"
        )

    return args


# ============================================================
# JSON 저장
# ============================================================

def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    tmp_path = path.with_name(
        path.name + ".tmp"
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

    tmp_path.replace(path)


# ============================================================
# BBox 검증
# ============================================================

def validate_bbox(
    bbox,
    width,
    height
):

    x1, y1, x2, y2 = map(
        int,
        bbox
    )

    x1, x2 = sorted(
        (x1, x2)
    )

    y1, y2 = sorted(
        (y1, y2)
    )

    x1 = max(
        0,
        min(
            x1,
            width - 1
        )
    )

    y1 = max(
        0,
        min(
            y1,
            height - 1
        )
    )

    x2 = max(
        0,
        min(
            x2,
            width
        )
    )

    y2 = max(
        0,
        min(
            y2,
            height
        )
    )

    if (
        x2 - x1 < 5
        or y2 - y1 < 5
    ):

        raise ValueError(
            f"Invalid BBox: "
            f"{[x1, y1, x2, y2]}"
        )

    return [
        x1,
        y1,
        x2,
        y2
    ]


# ============================================================
# 영상 첫 프레임 읽기
# ============================================================

def read_first_frame(
    video_path
):

    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():

        raise OSError(
            f"Cannot open video: "
            f"{video_path}"
        )

    try:

        ok, frame = capture.read()

        if not ok:

            raise RuntimeError(
                "Cannot read first frame: "
                f"{video_path}"
            )

        return frame

    finally:

        capture.release()


# ============================================================
# GUI BBox 선택
# ============================================================

def select_bbox(
    video_path,
    index,
    total
):

    frame = read_first_frame(
        video_path
    )

    height, width = (
        frame.shape[:2]
    )

    # --------------------------------------------
    # 화면 크기에 맞게 Preview 축소
    # 원본 좌표는 나중에 다시 복원한다.
    # --------------------------------------------

    scale = min(
        1.0,
        1200.0 / width,
        820.0 / height
    )

    display_width = max(
        1,
        round(
            width * scale
        )
    )

    display_height = max(
        1,
        round(
            height * scale
        )
    )

    preview = cv2.resize(
        frame,
        (
            display_width,
            display_height
        )
    )

    # --------------------------------------------
    # 영상 정보 표시
    # --------------------------------------------

    cv2.rectangle(
        preview,
        (0, 0),
        (
            display_width,
            70
        ),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        preview,
        (
            f"[{index}/{total}] "
            f"{video_path.name}"
        ),
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        preview,
        (
            "Select Climber | "
            "ENTER/SPACE = Confirm"
        ),
        (15, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    window_name = (
        "COMPOSE - "
        f"{index:02d}/{total:02d} - "
        f"{video_path.stem}"
    )

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        window_name,
        display_width,
        display_height
    )

    print()
    print(
        "=" * 70
    )

    print(
        f"[{index:02d}/{total:02d}] "
        f"{video_path.name}"
    )

    print(
        "Drag mouse around climber."
    )

    print(
        "ENTER or SPACE : Confirm"
    )

    print(
        "C              : Cancel selection"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------
    # OpenCV ROI 선택
    #
    # 반환 형식:
    # x, y, width, height
    # --------------------------------------------

    roi = cv2.selectROI(
        window_name,
        preview,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyWindow(
        window_name
    )

    x, y, w, h = map(
        int,
        roi
    )

    if (
        w <= 0
        or h <= 0
    ):

        raise KeyboardInterrupt(
            "BBox selection cancelled: "
            f"{video_path.name}"
        )

    # --------------------------------------------
    # Preview 좌표 → 원본 영상 좌표
    # --------------------------------------------

    bbox = [
        round(
            x / scale
        ),
        round(
            y / scale
        ),
        round(
            (x + w) / scale
        ),
        round(
            (y + h) / scale
        )
    ]

    bbox = validate_bbox(
        bbox,
        width,
        height
    )

    print(
        f"[BBox] {bbox}"
    )

    return bbox


# ============================================================
# 기존 결과 삭제
# ============================================================

def remove_existing_result(
    output_root,
    video
):

    sequence_dir = (
        output_root
        / video.stem
    )

    climber_bbox_dir = (
        sequence_dir
        / "climberBBox"
    )

    if climber_bbox_dir.exists():

        print(
            "[OVERWRITE] "
            "Removing existing directory:"
        )

        print(
            f"            "
            f"{climber_bbox_dir}"
        )

        shutil.rmtree(
            climber_bbox_dir
        )


# ============================================================
# 단일 영상 Tracker 실행
# ============================================================

def run_tracker(
    tracker,
    video,
    output_root,
    bbox,
    args
):

    sequence_output = (
        output_root
        / video.stem
    )

    # 기존 결과 삭제
    remove_existing_result(
        output_root,
        video
    )

    # 영상별 output 폴더는
    # 다른 holdmap / coordinates 등이 있을 수 있으므로
    # sequence 전체를 지우지는 않는다.
    #
    # climberBBox 폴더만 삭제한다.

    sequence_output.mkdir(
        parents=True,
        exist_ok=True
    )

    cmd = [
        sys.executable,
        str(tracker),

        "--video",
        str(video),

        "--output",
        str(sequence_output),

        "--bbox",
        str(bbox[0]),
        str(bbox[1]),
        str(bbox[2]),
        str(bbox[3]),

        "--chunk-size",
        str(args.chunk_size),

        "--frame-step",
        str(args.frame_step),

        "--debug-every",
        str(args.debug_every),

        "--device",
        args.device,

        "--precision",
        args.precision
    ]

    if args.max_frames > 0:

        cmd.extend(
            [
                "--max-frames",
                str(
                    args.max_frames
                )
            ]
        )

    print()
    print(
        "=" * 70
    )

    print(
        "SAM2 TRACKING"
    )

    print(
        "=" * 70
    )

    print(
        f"Video : {video.name}"
    )

    print(
        f"BBox  : {bbox}"
    )

    print(
        f"Output: {sequence_output}"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------
    # 기존 tracker를 별도 process로 실행
    #
    # sys.executable 사용:
    # 현재 conda environment의 Python 사용
    # --------------------------------------------

    result = subprocess.run(
        cmd,
        check=False
    )

    return result.returncode


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()

    # --------------------------------------------
    # 절대 경로 변환
    # --------------------------------------------

    input_dir = (
        args.input_dir
        .expanduser()
        .resolve()
    )

    output_root = (
        args.output_root
        .expanduser()
        .resolve()
    )

    tracker = (
        args.tracker
        .expanduser()
        .resolve()
    )

    # --------------------------------------------
    # 경로 검사
    # --------------------------------------------

    if not input_dir.is_dir():

        raise FileNotFoundError(
            "Input directory not found: "
            f"{input_dir}"
        )

    if not tracker.is_file():

        raise FileNotFoundError(
            "Tracker not found: "
            f"{tracker}"
        )

    output_root.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------
    # MP4 목록
    # --------------------------------------------

    videos = sorted(
        [
            path
            for path
            in input_dir.iterdir()

            if (
                path.is_file()
                and
                path.suffix.lower()
                == ".mp4"
            )
        ]
    )

    if not videos:

        raise RuntimeError(
            "No MP4 files found in: "
            f"{input_dir}"
        )

    total = len(
        videos
    )

    print()
    print(
        "=" * 70
    )

    print(
        "COMPOSE ASCENDMOTION "
        "BATCH TRACKER"
    )

    print(
        "=" * 70
    )

    print(
        f"Input   : {input_dir}"
    )

    print(
        f"Output  : {output_root}"
    )

    print(
        f"Tracker : {tracker}"
    )

    print(
        f"Videos  : {total}"
    )

    print(
        f"Chunk   : {args.chunk_size}"
    )

    print(
        f"Step    : {args.frame_step}"
    )

    print(
        "=" * 70
    )

    # ========================================================
    # PHASE 1
    #
    # 모든 영상에 대해 먼저 BBox만 선택한다.
    # ========================================================

    print()
    print(
        "#" * 70
    )

    print(
        "PHASE 1 / 2"
    )

    print(
        "SELECT INITIAL BBOX "
        "FOR ALL VIDEOS"
    )

    print(
        "#" * 70
    )

    bbox_data = {}

    bbox_json = (
        output_root
        / "bbox_selections.json"
    )

    for index, video in enumerate(
        videos,
        start=1
    ):

        bbox = select_bbox(
            video,
            index,
            total
        )

        bbox_data[
            video.name
        ] = {
            "video_name": (
                video.name
            ),

            "video_path": (
                str(video)
            ),

            "bbox_xyxy": (
                bbox
            )
        }

        # ----------------------------------------
        # 매 영상 선택 직후 저장
        #
        # 중간에 프로그램을 종료해도
        # 지금까지 선택한 좌표 확인 가능
        # ----------------------------------------

        save_json(
            bbox_json,
            bbox_data
        )

    print()
    print(
        "=" * 70
    )

    print(
        "ALL BBOX SELECTION COMPLETE"
    )

    print(
        f"BBox JSON: "
        f"{bbox_json}"
    )

    print(
        "=" * 70
    )

    # ========================================================
    # PHASE 2
    #
    # 모든 영상 SAM2 자동 Tracking
    # ========================================================

    print()
    print(
        "#" * 70
    )

    print(
        "PHASE 2 / 2"
    )

    print(
        "RUN SAM2 TRACKING "
        "FOR ALL VIDEOS"
    )

    print(
        "#" * 70
    )

    success = []
    failed = []

    for index, video in enumerate(
        videos,
        start=1
    ):

        print()
        print(
            "#" * 70
        )

        print(
            f"VIDEO "
            f"{index:02d}/{total:02d}"
        )

        print(
            f"{video.name}"
        )

        print(
            "#" * 70
        )

        bbox = (
            bbox_data[
                video.name
            ][
                "bbox_xyxy"
            ]
        )

        try:

            return_code = run_tracker(
                tracker=tracker,
                video=video,
                output_root=output_root,
                bbox=bbox,
                args=args
            )

        except Exception as exc:

            print()
            print(
                "[FAILED]"
            )

            print(
                f"{type(exc).__name__}: "
                f"{exc}"
            )

            failed.append(
                {
                    "video": (
                        video.name
                    ),
                    "reason": (
                        str(exc)
                    )
                }
            )

            # 한 영상 실패해도
            # 다음 영상 계속 처리
            continue

        if return_code == 0:

            print()
            print(
                f"[DONE] "
                f"{video.name}"
            )

            success.append(
                video.name
            )

        else:

            print()
            print(
                f"[FAILED] "
                f"{video.name}"
            )

            print(
                f"Return code: "
                f"{return_code}"
            )

            failed.append(
                {
                    "video": (
                        video.name
                    ),
                    "reason": (
                        "tracker returned "
                        f"{return_code}"
                    )
                }
            )

    # ========================================================
    # 결과 요약
    # ========================================================

    summary = {
        "total": (
            total
        ),

        "success_count": (
            len(success)
        ),

        "failed_count": (
            len(failed)
        ),

        "success": (
            success
        ),

        "failed": (
            failed
        )
    }

    summary_path = (
        output_root
        / "batch_summary.json"
    )

    save_json(
        summary_path,
        summary
    )

    print()
    print(
        "=" * 70
    )

    print(
        "ASCENDMOTION BATCH COMPLETE"
    )

    print(
        "=" * 70
    )

    print(
        f"Total   : "
        f"{total}"
    )

    print(
        f"Success : "
        f"{len(success)}"
    )

    print(
        f"Failed  : "
        f"{len(failed)}"
    )

    print(
        f"Summary : "
        f"{summary_path}"
    )

    if failed:

        print()
        print(
            "FAILED VIDEOS"
        )

        for item in failed:

            print(
                f" - "
                f"{item['video']}"
            )

            print(
                f"   "
                f"{item['reason']}"
            )

    print(
        "=" * 70
    )


# ============================================================
# 실행
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        cv2.destroyAllWindows()

        print()
        print(
            "[CANCELLED] "
            "User cancelled batch processing"
        )

        sys.exit(130)

    except Exception as exc:

        cv2.destroyAllWindows()

        print()
        print(
            "[ERROR] "
            f"{type(exc).__name__}: "
            f"{exc}"
        )

        raise