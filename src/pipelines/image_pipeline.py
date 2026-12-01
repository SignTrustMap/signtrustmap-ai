from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import os
import shutil
import tempfile
import uuid

import cv2

from src.core.config import STM_CANDIDATE_NAMESPACE
from src.infrastructure.minio_client import minio_client


def _upload_crop_task(crop_path: str, crop_key: str, index: int) -> str:
    uploaded, crop_storage_key = minio_client.upload_file(
        crop_path,
        crop_key,
        content_type="image/jpeg",
    )
    if not uploaded or not crop_storage_key:
        raise RuntimeError(f"Could not upload crop for detection {index}")
    return crop_storage_key


def infer_image(
    submission_id: str,
    detector,
    image_path: str,
    source_object_key: str,
    classifier=None,
    conf: float = 0.6,
    device: int = 0,
    inference_lock=None,
) -> dict:
    """Run image inference and return storage-backed candidate data."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot decode image file: {image_path}")

    image_height, image_width = image.shape[:2]
    lock_ctx = inference_lock if inference_lock is not None else nullcontext()
    with lock_ctx:
        detections = detector.detect(image_path, conf=conf, device=device)
        classification_results = []
        if classifier is not None and detections:
            crops = [classifier.crop_box(image, item["box_xyxy"]) for item in detections]
            classification_results = classifier.classify_crops_batch(crops, return_features=True)

    signs = []
    upload_tasks = []
    artifact_dir = tempfile.mkdtemp(prefix=f"stm-{submission_id}-")
    try:
        for index, detection in enumerate(detections):
            class_result = classification_results[index] if classification_results else {}
            top1 = class_result.get("top1")
            top5 = class_result.get("top5", [])
            all_predictions = class_result.get("all_predictions", [])
            has_classification = (top1 is not None and top1.get("class_id") is not None) or class_result.get("class_id") is not None
            top1_cid = top1.get("class_id") if top1 else None
            cres_cid = class_result.get("class_id")
            class_id = top1_cid if top1_cid is not None else (cres_cid if cres_cid is not None else detection["class_id"])
            class_name = (top1.get("class_name") if top1 else None) or class_result.get("class_name") or detection["class_name"]
            classify_confidence = (top1.get("classify_confidence") if top1 else None) or class_result.get("classify_confidence") if has_classification else None
            confidence = classify_confidence if classify_confidence is not None else detection["confidence"]

            x1, y1, x2, y2 = [int(round(value)) for value in detection["box_xyxy"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2 = min(image_width, x2)
            y2 = min(image_height, y2)
            crop = image[y1:y2, x1:x2]
            crop_key = f"candidates/{submission_id}/image-{index}.jpg"
            crop_path = os.path.join(artifact_dir, f"image-{index}.jpg")
            if crop.size == 0 or not cv2.imwrite(crop_path, crop):
                raise RuntimeError(f"Could not create crop for detection {index}")

            box_values = [round(float(v), 1) for v in detection["box_xyxy"][:4]]
            seed = f"{submission_id}:img:{index}:{box_values[0]}_{box_values[1]}_{box_values[2]}_{box_values[3]}"
            candidate_id = uuid.uuid5(STM_CANDIDATE_NAMESPACE, seed)

            sign_entry = {
                "candidate_id": str(candidate_id),
                "track_id": None,
                "class_id": class_id,
                "class_name": class_name,
                "standard_code": top1.get("standard_code") if top1 else None,
                "name_vi": top1.get("name_vi") if top1 else None,
                "confidence": confidence,
                "detect_confidence": detection.get("detect_confidence", detection["confidence"]),
                "classify_confidence": classify_confidence,
                "top1": top1,
                "top5": top5,
                "all_predictions": all_predictions,
                "box_xyxy": detection["box_xyxy"],
                "best_frame_key": source_object_key,
                "sign_crop_key": "",
                "frame_index": 0,
                "timestamp_seconds": 0.0,
            }
            if class_result.get("visual_embedding") is not None:
                sign_entry["visual_embedding"] = class_result["visual_embedding"]
            if class_result.get("probabilities") is not None:
                sign_entry["probabilities"] = class_result["probabilities"]
            signs.append(sign_entry)
            upload_tasks.append((index, crop_path, crop_key))

        if upload_tasks:
            max_workers = min(4, len(upload_tasks))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    (idx, executor.submit(_upload_crop_task, c_path, c_key, idx))
                    for idx, c_path, c_key in upload_tasks
                ]
                for idx, future in futures:
                    signs[idx]["sign_crop_key"] = future.result()
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)

    return {
        "image_width": image_width,
        "image_height": image_height,
        "total_frames": 1,
        "signs": signs,
    }
