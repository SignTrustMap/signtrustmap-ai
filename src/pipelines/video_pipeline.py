from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import os
import shutil
import tempfile
import uuid

import cv2
from loguru import logger

from src.core.config import STM_CANDIDATE_NAMESPACE
from src.infrastructure.minio_client import minio_client
from src.pipelines.frame_extractor import extract_video_frame


def _upload_track_artifact(local_path: str, object_key: str, track_id) -> str:
    uploaded, storage_key = minio_client.upload_file(
        local_path, object_key, content_type="image/jpeg"
    )
    if not uploaded or not storage_key:
        raise RuntimeError(f"Could not upload artifacts for track {track_id}")
    return storage_key


def _extract_candidate_crops_and_frames(
    video_path: str,
    candidates_by_track: dict,
    artifact_dir: str,
    classifier=None,
) -> list[dict]:
    frame_requests: dict[int, list[tuple]] = {}
    for track_id, candidates in candidates_by_track.items():
        for candidate in candidates:
            frame_requests.setdefault(candidate["frame_idx"], []).append((track_id, candidate))

    if not frame_requests:
        return []

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        logger.error(f"Cannot open video file for candidate extraction: {video_path}")
        return []

    extracted_items = []
    saved_frames: set[int] = set()
    current_pos = 0
    try:
        for target_idx in sorted(frame_requests.keys()):
            frame = None
            if target_idx == current_pos:
                ret, frame = capture.read()
                current_pos = target_idx + 1 if ret else current_pos
            elif 0 < target_idx - current_pos <= 30:
                while current_pos < target_idx:
                    if not capture.grab():
                        break
                    current_pos += 1
                if current_pos == target_idx:
                    ret, frame = capture.retrieve()
                    current_pos = target_idx + 1 if ret else current_pos
            else:
                capture.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                ret, frame = capture.read()
                current_pos = target_idx + 1 if ret else current_pos

            if frame is None:
                logger.warning(f"Failed to read frame {target_idx} from video: {video_path}")
                continue

            shared_frame_path = os.path.join(artifact_dir, f"frame-{target_idx}.jpg")
            if target_idx not in saved_frames:
                if not cv2.imwrite(shared_frame_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    logger.warning(f"Failed to write extracted frame {target_idx} to: {shared_frame_path}")
                    continue
                saved_frames.add(target_idx)

            for track_id, candidate in frame_requests[target_idx]:
                crop = classifier.crop_box(frame, candidate["box_xyxy"]) if classifier is not None else _crop_box(frame, candidate["box_xyxy"])
                extracted_items.append({
                    "track_id": track_id,
                    "candidate": candidate,
                    "frame_path": shared_frame_path,
                    "crop": crop,
                })
    finally:
        capture.release()

    logger.debug(f"Extracted {len(saved_frames)} unique frame(s) for {len(extracted_items)} track candidate(s).")
    return extracted_items


def infer_video(
    submission_id: str,
    detector,
    video_path: str,
    classifier=None,
    conf: float = 0.6,
    device: int = 0,
    inference_lock=None,
) -> dict:
    """Track signs in a video and return one candidate per track."""
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total_video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()

    lock_ctx = inference_lock if inference_lock is not None else nullcontext()
    groups = {}
    frames_processed = 0
    with lock_ctx:
        for frame_idx, tracked_objects in detector.track(video_path, conf=conf, device=device):
            frames_processed = frame_idx + 1
            for tracked_object in tracked_objects:
                groups.setdefault(tracked_object["id"], []).append({
                    **tracked_object,
                    "frame_idx": frame_idx,
                    "timestamp_seconds": round(frame_idx / fps, 3),
                })

    if not groups:
        return {
            "video_fps": round(fps, 2),
            "total_frames": frames_processed or total_video_frames,
            "signs": [],
        }

    candidates_by_track = {
        track_id: _top_candidates(detections, conf)
        for track_id, detections in groups.items()
    }

    artifact_dir = tempfile.mkdtemp(prefix=f"stm-{submission_id}-")
    signs = []
    try:
        extracted_items = _extract_candidate_crops_and_frames(
            video_path,
            candidates_by_track,
            artifact_dir,
            classifier=classifier,
        )

        class_results = []
        if classifier is not None and extracted_items:
            crops = [item["crop"] for item in extracted_items]
            with lock_ctx:
                class_results = classifier.classify_crops_batch(crops, batch_size=8, return_features=True)

        best_by_track: dict = {}
        for idx, item in enumerate(extracted_items):
            track_id = item["track_id"]
            candidate = item["candidate"]
            class_id = candidate["class_id"]
            class_name = candidate["class_name"]
            classify_confidence = None
            top1 = None
            top5 = []
            all_predictions = []
            visual_embedding = None
            probabilities = None

            if classifier is not None and idx < len(class_results):
                result = class_results[idx]
                top1 = result.get("top1")
                top5 = result.get("top5", [])
                all_predictions = result.get("all_predictions", [])
                cid = (top1.get("class_id") if top1 else None) or result.get("class_id")
                if cid is not None:
                    class_id = cid
                    class_name = (top1.get("class_name") if top1 else None) or result["class_name"]
                    classify_confidence = (top1.get("classify_confidence") if top1 else None) or result.get("classify_confidence")
                visual_embedding = result.get("visual_embedding")
                probabilities = result.get("probabilities")

            score = candidate.get("detect_confidence", candidate["confidence"])
            score *= classify_confidence if classify_confidence is not None else 1.0

            prev = best_by_track.get(track_id)
            if prev is None or score > prev["score"]:
                best_by_track[track_id] = {
                    "candidate": candidate,
                    "class_id": class_id,
                    "class_name": class_name,
                    "classify_confidence": classify_confidence,
                    "top1": top1,
                    "top5": top5,
                    "all_predictions": all_predictions,
                    "frame_path": item["frame_path"],
                    "crop": item["crop"],
                    "score": score,
                    "visual_embedding": visual_embedding,
                    "probabilities": probabilities,
                }

        upload_jobs = []
        for track_id, best in best_by_track.items():
            crop_path = os.path.join(artifact_dir, f"track-{track_id}-crop.jpg")
            crop = best["crop"]
            if crop is None or crop.size == 0 or not cv2.imwrite(crop_path, crop):
                raise RuntimeError(f"Could not create crop for track {track_id}")

            candidate = best["candidate"]
            classify_confidence = best["classify_confidence"]
            seed = f"{submission_id}:track:{track_id}"
            candidate_id = uuid.uuid5(STM_CANDIDATE_NAMESPACE, seed)
            top1 = best.get("top1")
            sign_entry = {
                "candidate_id": str(candidate_id),
                "track_id": track_id,
                "class_id": best["class_id"],
                "class_name": best["class_name"],
                "standard_code": top1.get("standard_code") if top1 else None,
                "name_vi": top1.get("name_vi") if top1 else None,
                "confidence": classify_confidence if classify_confidence is not None else candidate["confidence"],
                "detect_confidence": candidate.get("detect_confidence", candidate["confidence"]),
                "classify_confidence": classify_confidence,
                "top1": best.get("top1"),
                "top5": best.get("top5", []),
                "all_predictions": best.get("all_predictions", []),
                "box_xyxy": candidate["box_xyxy"],
                "best_frame_key": "",
                "sign_crop_key": "",
                "frame_index": candidate["frame_idx"],
                "timestamp_seconds": candidate["timestamp_seconds"],
            }
            if best.get("visual_embedding") is not None:
                sign_entry["visual_embedding"] = best["visual_embedding"]
            if best.get("probabilities") is not None:
                sign_entry["probabilities"] = best["probabilities"]
            sign_idx = len(signs)
            signs.append(sign_entry)

            frame_key = f"candidates/{submission_id}/track-{track_id}-frame.jpg"
            crop_key = f"candidates/{submission_id}/track-{track_id}-crop.jpg"
            upload_jobs.append((sign_idx, "best_frame_key", best["frame_path"], frame_key, track_id))
            upload_jobs.append((sign_idx, "sign_crop_key", crop_path, crop_key, track_id))

        if upload_jobs:
            max_workers = min(4, len(upload_jobs))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    (sign_idx, field_name, executor.submit(_upload_track_artifact, local_p, obj_k, tid))
                    for sign_idx, field_name, local_p, obj_k, tid in upload_jobs
                ]
                for sign_idx, field_name, future in futures:
                    signs[sign_idx][field_name] = future.result()
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)

    return {
        "video_fps": round(fps, 2),
        "total_frames": frames_processed or total_video_frames,
        "signs": signs,
    }


def _top_candidates(detections: list[dict], confidence: float) -> list[dict]:
    return sorted(
        (item for item in detections if item.get("confidence", 0.0) >= confidence),
        key=lambda item: (
            item.get("confidence", 0.0),
            (item["box_xyxy"][2] - item["box_xyxy"][0])
            * (item["box_xyxy"][3] - item["box_xyxy"][1]),
        ),
        reverse=True,
    )[:3]


def _best_candidate(candidates, video_path, artifact_dir, track_id, classifier):
    best = None
    for candidate in candidates:
        frame_path = os.path.join(
            artifact_dir,
            f"track-{track_id}-frame-{candidate['frame_idx']}.jpg",
        )
        if not extract_video_frame(video_path, candidate["frame_idx"], frame_path):
            continue
        frame = cv2.imread(frame_path)
        if frame is None:
            continue

        class_id = candidate["class_id"]
        class_name = candidate["class_name"]
        classify_confidence = None
        top1 = None
        top5 = []
        all_predictions = []
        if classifier is not None:
            result = classifier.classify_crop(
                classifier.crop_box(frame, candidate["box_xyxy"]),
                return_features=True,
            )
            top1 = result.get("top1")
            top5 = result.get("top5", [])
            all_predictions = result.get("all_predictions", [])
            cid = (top1.get("class_id") if top1 else None) or result.get("class_id")
            if cid is not None:
                class_id = cid
                class_name = (top1.get("class_name") if top1 else None) or result["class_name"]
                classify_confidence = (top1.get("classify_confidence") if top1 else None) or result.get("classify_confidence")
        score = candidate.get("detect_confidence", candidate["confidence"])
        score *= classify_confidence if classify_confidence is not None else 1.0
        if best is None or score > best["score"]:
            best = {
                "candidate": candidate,
                "class_id": class_id,
                "class_name": class_name,
                "classify_confidence": classify_confidence,
                "top1": top1,
                "top5": top5,
                "all_predictions": all_predictions,
                "frame": frame,
                "frame_path": frame_path,
                "score": score,
                "visual_embedding": result.get("visual_embedding") if classifier is not None else None,
                "probabilities": result.get("probabilities") if classifier is not None else None,
            }
    return best


def _crop_box(image, box_xyxy):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = [int(round(value)) for value in box_xyxy]
    return image[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
