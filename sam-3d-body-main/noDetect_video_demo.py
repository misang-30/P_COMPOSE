#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent  # sam-3d-body-main/
COMPOSE_ROOT = SCRIPT_DIR.parent               # _Compose_SAM/
CSV_FIELDS = [
    "frame_index", "timestamp_s", "person_index", "data_type",
    "point_index", "x", "y", "z",
]


def parse_args():
    p = argparse.ArgumentParser(
        description="SAM 3D Body pose estimation using SAM2 Climber BBox JSON (no detector)"
    )
    p.add_argument(
        "--sequence_dir", "--output_dir", dest="sequence_dir", required=True,
        type=Path, help="Output sequence folder, e.g. output/TheWayUp/p1_green"
    )
    p.add_argument("--video", type=Path, default=None,
                   help="Optional video override (otherwise derived from sequence_dir)")
    p.add_argument("--bbox_json", type=Path, default=None,
                   help="Optional BBox JSON override (otherwise climberBBox/<sequence>_bbox.json)")
    p.add_argument("--checkpoint_path", required=True, type=Path)
    p.add_argument("--mhr_path", default="", help="MHR model file; alternatively SAM3D_MHR_PATH")
    p.add_argument("--fov_name", default="moge2",
                   help="Optional FOV estimator, 'none' to use default camera intrinsics")
    p.add_argument("--fov_path", default="",
                   help="Optional FOV model path; alternatively SAM3D_FOV_PATH")
    p.add_argument("--frame_stride", type=int, default=6,
                   help="SAM 3D Body inference every N ORIGINAL frames (default: 6)")
    p.add_argument("--mesh_alpha", type=float, default=0.65)
    p.add_argument("--bbox_padding", type=float, default=1.0,
                   help="BBox width/height multiplier, >= 1.0 (default 1.0)")
    p.add_argument("--missing_bbox", choices=("skip", "error"), default="skip",
                   help="Skip inference for absent/invalid BBox, or raise error")
    p.add_argument("--max_frames", type=int, default=0,
                   help="Limit original frames for test; 0 means all")
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite previous pose CSV/mesh PNG/metadata; other folders untouched")
    args = p.parse_args()
    if args.frame_stride < 1:
        p.error("--frame_stride must be >= 1")
    if not 0.0 <= args.mesh_alpha <= 1.0:
        p.error("--mesh_alpha must be between 0 and 1")
    if args.bbox_padding < 1.0:
        p.error("--bbox_padding must be >= 1.0")
    if args.max_frames < 0:
        p.error("--max_frames must be >= 0")
    return args


def resolve_paths(args):
    sequence_dir = args.sequence_dir.expanduser().resolve()
    name = sequence_dir.name
    dataset = sequence_dir.parent.name
    video = (
        args.video.expanduser().resolve() if args.video
        else COMPOSE_ROOT / "input" / dataset / f"{name}.mp4"
    )
    bbox_json = (
        args.bbox_json.expanduser().resolve() if args.bbox_json
        else sequence_dir / "climberBBox" / f"{name}_bbox.json"
    )
    return sequence_dir, video, bbox_json


def load_bbox_data(json_path, video_path, width, height, fps):
    if not json_path.is_file():
        raise FileNotFoundError(f"SAM2 BBox JSON not found: {json_path}")
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("frames"), list):
        raise ValueError("BBox JSON must be a dictionary with a 'frames' list")
    if data.get("status") != "complete":
        raise ValueError(
            f"BBox JSON status is {data.get('status')!r}, not 'complete'. "
            "Finish SAM2 tracking before pose estimation."
        )
    if data.get("width") is not None and int(data["width"]) != width:
        raise ValueError(f"BBox JSON width mismatch: {data['width']} vs video {width}")
    if data.get("height") is not None and int(data["height"]) != height:
        raise ValueError(f"BBox JSON height mismatch: {data['height']} vs video {height}")
    if data.get("fps") is not None and abs(float(data["fps"]) - fps) > 0.05:
        raise ValueError(f"BBox JSON fps mismatch: {data['fps']} vs video {fps}")
    if data.get("source_video"):
        source = Path(data["source_video"])
        if source.name != video_path.name:
            raise ValueError(f"BBox JSON video mismatch: {source.name} vs {video_path.name}")

    frame_map = {}
    for entry in data["frames"]:
        if not isinstance(entry, dict) or "frame_idx" not in entry:
            raise ValueError("SAM2 frame entry lacks 'frame_idx'")
        frame_idx = int(entry["frame_idx"])
        if frame_idx < 0 or frame_idx in frame_map:
            raise ValueError(f"Invalid or duplicate BBox frame: {frame_idx}")
        frame_map[frame_idx] = entry
    if not frame_map:
        raise ValueError("No frame entries found in SAM2 BBox JSON")
    return data, frame_map


def valid_bbox(entry, width, height, padding=1.0):
    if entry is None or entry.get("bbox_xyxy") is None:
        return None
    box = np.asarray(entry["bbox_xyxy"], dtype=np.float32).reshape(-1)
    if box.size != 4 or not np.isfinite(box).all():
        return None
    x1, y1, x2, y2 = map(float, box)
    # Tracker uses xyxy with x2/y2 exclusive in original image coordinates.
    if x2 <= x1 or y2 <= y1:
        return None
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    half_w, half_h = (x2 - x1) * padding / 2, (y2 - y1) * padding / 2
    padded = np.array([
        max(0.0, center_x - half_w), max(0.0, center_y - half_h),
        min(float(width), center_x + half_w), min(float(height), center_y + half_h)
    ], dtype=np.float32)
    if padded[2] - padded[0] < 2 or padded[3] - padded[1] < 2:
        return None
    return padded


def make_estimator(args):
    # Keep the original video_demo.py model loading/FOV logic, WITHOUT ViTDet.
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_sam_3d_body(
        str(args.checkpoint_path.expanduser().resolve()),
        device=device,
        mhr_path=args.mhr_path or os.getenv("SAM3D_MHR_PATH", ""),
    )
    fov_estimator = None
    if args.fov_name and args.fov_name.lower() != "none":
        from tools.build_fov_estimator import FOVEstimator
        fov_path = args.fov_path or os.getenv("SAM3D_FOV_PATH", "")
        fov_estimator = FOVEstimator(args.fov_name, device=device, path=fov_path)

    return SAM3DBodyEstimator(
        model, cfg, human_detector=None, human_segmentor=None,
        fov_estimator=fov_estimator,
    )


def write_csv(path, frame_idx, timestamp_s, outputs):
    # Preserve video_demo.py CSV columns/types, but person_index=0 is the
    # SAM2-selected climber, never a ViTDet detection index.
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for person_idx, person in enumerate(outputs):
            kpts_2d = np.asarray(person["pred_keypoints_2d"], dtype=np.float32)
            kpts_3d = np.asarray(person["pred_keypoints_3d"], dtype=np.float32)
            vertices = np.asarray(person["pred_vertices"], dtype=np.float32)
            cam_t = np.asarray(person["pred_cam_t"], dtype=np.float32).reshape(-1)
            focal_length = float(np.asarray(person["focal_length"]).reshape(-1)[0])

            def row(dtype, idx, x, y="", z=""):
                writer.writerow({
                    "frame_index": frame_idx, "timestamp_s": timestamp_s,
                    "person_index": person_idx, "data_type": dtype,
                    "point_index": idx, "x": x, "y": y, "z": z,
                })



# ====================== CSV Output ======================
# 저장 : 2D Keypoints, 3D Keypoints, Camera Translation, Focal Length
# 저장에서 제외 : Vertices 
# ========================================================
            for i, pt in enumerate(kpts_2d):
                row("keypoint_2d", i, float(pt[0]), float(pt[1]))
            for i, pt in enumerate(kpts_3d):
                row("keypoint_3d", i, float(pt[0]), float(pt[1]), float(pt[2]))
            # 
            # for i, pt in enumerate(vertices):
            #     row("vertex", i, float(pt[0]), float(pt[1]), float(pt[2]))
            row("camera_translation", 0, float(cam_t[0]), float(cam_t[1]), float(cam_t[2]))
            row("focal_length", 0, focal_length)


def write_mesh_rgba(path, frame_bgr, outputs, faces, mesh_alpha):
    # Same output concept as the original video_demo.py: transparent BGRA mesh.
    from sam_3d_body.visualization.renderer import Renderer
    layer = np.zeros((*frame_bgr.shape[:2], 4), dtype=np.uint8)
    for person in outputs:
        vertices = np.asarray(person["pred_vertices"], dtype=np.float32)
        cam_t = np.asarray(person["pred_cam_t"], dtype=np.float32)
        renderer = Renderer(focal_length=person["focal_length"], faces=faces)
        rgba = renderer(
            vertices, cam_t, frame_bgr,
            return_rgba=True, mesh_base_color=(0.65, 0.74, 0.86),
        )
        mesh = np.clip(rgba * 255, 0, 255).astype(np.uint8)
        mesh = mesh[..., [2, 1, 0, 3]]  # RGBA -> BGRA
        mesh[..., 3] = (mesh[..., 3].astype(np.float32) * mesh_alpha).astype(np.uint8)
        # One externally specified BBox => one person, so this is normally a copy.
        src_a = mesh[..., 3:4].astype(np.float32) / 255.0
        dst_a = layer[..., 3:4].astype(np.float32) / 255.0
        out_a = src_a + dst_a * (1.0 - src_a)
        layer[..., :3] = np.clip(
            mesh[..., :3] * src_a + layer[..., :3] * (1.0 - src_a), 0, 255
        ).astype(np.uint8)
        layer[..., 3:4] = np.clip(out_a * 255, 0, 255).astype(np.uint8)
    if not cv2.imwrite(str(path), layer):
        raise OSError(f"Cannot write mesh PNG: {path}")


def check_previous_outputs(seq_dir, overwrite):
    coords_dir = seq_dir / "coordinates"
    mesh_dir = seq_dir / "mesh_rgba"
    existing = (
        list(coords_dir.glob("frame_*.csv")) if coords_dir.exists() else []
    ) + (
        list(mesh_dir.glob("frame_*.png")) if mesh_dir.exists() else []
    )
    if (seq_dir / "metadata.json").is_file():
        existing.append(seq_dir / "metadata.json")
    if existing and not overwrite:
        raise FileExistsError(
            f"Existing pose output found ({existing[0]}). "
            "Pass --overwrite to replace existing pose outputs. "
            "Holdmap, climberBBox and hold_usage are never deleted."
        )
    if overwrite:
        # Remove only outputs this script produces, not arbitrary folder contents.
        for path in existing:
            if path.is_file():
                path.unlink()
    coords_dir.mkdir(parents=True, exist_ok=True)
    mesh_dir.mkdir(parents=True, exist_ok=True)
    return coords_dir, mesh_dir


def main():
    args = parse_args()
    seq_dir, video_path, json_path = resolve_paths(args)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not args.checkpoint_path.expanduser().is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Input video has invalid FPS")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        bbox_meta, frame_map = load_bbox_data(json_path, video_path, width, height, fps)
        coords_dir, mesh_dir = check_previous_outputs(seq_dir, args.overwrite)

        print("\n========== COMPOSE / noDetect SAM 3D Body ==========")
        print(f"Video       : {video_path}")
        print(f"BBox JSON   : {json_path}")
        print(f"Output      : {seq_dir}")
        print(f"FPS         : {fps:.3f} | Total frames: {total_frames}")
        print(f"Stride      : {args.frame_stride} | Padding: {args.bbox_padding}")
        print("Human detector: OFF (BBox supplied from SAM2)")
        print("=================================================\n")

        estimator = make_estimator(args)
        processed_frames = 0
        posed_frames = 0
        missing_bbox_frames = []
        inferred_frame_indices = []
        output_frame_statuses = {}
        max_count = args.max_frames if args.max_frames else total_frames
        with torch.inference_mode():
            for idx in tqdm(range(min(total_frames, max_count)), desc="SAM3D (external BBox)"):
                ok, bgr = cap.read()
                if not ok:
                    print(f"[WARN] Video ended early at frame {idx}")
                    break
                if idx % args.frame_stride != 0:
                    continue
                processed_frames += 1
                stem = f"frame_{idx:06d}"
                entry = frame_map.get(idx)
                bbox = valid_bbox(entry, width, height, args.bbox_padding)
                timestamp_s = idx / fps
                if bbox is None:
                    if args.missing_bbox == "error":
                        raise ValueError(f"Missing/invalid BBox for sampled frame {idx}")
                    missing_bbox_frames.append(idx)
                    outputs = []
                    output_frame_statuses[str(idx)] = "missing_bbox"
                else:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    # bboxes shape: (N,4) and input coordinates are original pixels.
                    outputs = estimator.process_one_image(
                        rgb, bboxes=bbox.reshape(1, 4), use_mask=False
                    )
                    output_frame_statuses[str(idx)] = "posed" if outputs else "no_pose_output"
                    if outputs:
                        posed_frames += 1
                        inferred_frame_indices.append(idx)

                # Write blank CSV + transparent PNG when BBox is unavailable.
                # This preserves the original-video frame index and viewer alignment.
                write_csv(coords_dir / f"{stem}.csv", idx, timestamp_s, outputs)
                write_mesh_rgba(mesh_dir / f"{stem}.png", bgr, outputs,
                                estimator.faces, args.mesh_alpha)

        metadata = {
            "video": str(video_path),
            "source_fps": fps,
            "total_frames": total_frames,
            "frame_stride": args.frame_stride,
            "processed_fps": fps / args.frame_stride,
            "processed_frame_count": processed_frames,
            "pose_success_frame_count": posed_frames,
            "mesh_alpha": args.mesh_alpha,
            "coordinate_format": "csv",
            "coordinate_columns": CSV_FIELDS,
            "coordinate_types": [
                "keypoint_2d", "keypoint_3d", "vertex",
                "camera_translation", "focal_length"
            ],
            "bbox_source": str(json_path),
            "bbox_model": bbox_meta.get("model", "SAM2"),
            "bbox_padding": args.bbox_padding,
            "bbox_missing_policy": args.missing_bbox,
            "bbox_missing_frames": missing_bbox_frames,
            "pose_frame_indices": inferred_frame_indices,
            "frame_statuses": output_frame_statuses,
            "detector": "none (external SAM2 BBox)",
            "note": "person_index=0 is the SAM2-selected climber; frames inferred independently",
        }
        (seq_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("\n============== COMPLETE ==============")
        print(f"Sampled frames : {processed_frames}")
        print(f"Pose successes : {posed_frames}")
        print(f"Missing BBoxes : {len(missing_bbox_frames)}")
        print(f"Coordinates    : {coords_dir}")
        print(f"Mesh overlays  : {mesh_dir}")
        print(f"Metadata       : {seq_dir / 'metadata.json'}")
        print("======================================")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
