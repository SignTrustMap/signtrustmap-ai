from datetime import datetime, timezone
import hmac
import mimetypes
import os
import tempfile
import time
from typing import Any, Dict, List, Optional
import urllib.parse
import uuid

import cv2
import httpx
import numpy as np
from fastapi import APIRouter, File, Form, Header, HTTPException, Query, UploadFile, status
from loguru import logger
from sqlalchemy import func
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from src.api.schemas.inference import (
    EarlyClassificationRequest,
    EarlyClassificationResponse,
    InferenceTestCandidate,
    InferenceTestDetection,
    InferenceTestHistoryResponse,
    InferenceTestResponse,
    InferenceTestVersionInfo,
    SubmissionInferenceRequest,
    SubmissionInferenceResponse,
)
from src.core.class_manager import class_manager
from src.core.config import settings
from src.core.config_manager import config_manager
from src.core.few_shot_manager import few_shot_manager
from src.core.model_manager import model_manager
from src.infrastructure.db import sync_engine
from src.infrastructure.minio_client import minio_client
from src.infrastructure.models import InferenceTestRun, ModelClass, ModelVersion
from src.pipelines.inference_engine import inference_engine


router = APIRouter(tags=["Inference"])
_test_table_ensured = False


def _extract_s3_reference(url_or_key: str) -> tuple[str, str]:
    """Extract (bucket, object_key) from an S3 URL or relative key."""
    clean = url_or_key.strip()
    if clean.startswith("http://") or clean.startswith("https://"):
        parsed = urllib.parse.urlparse(clean)
        path = parsed.path.lstrip("/")
        parts = path.split("/", 1)
        if len(parts) == 2:
            bucket, key = parts
            return bucket, key
        return settings.MINIO_OUTPUT_BUCKET, path
    clean = clean.lstrip("/")
    parts = clean.split("/", 1)
    if len(parts) == 2 and parts[0] == settings.MINIO_OUTPUT_BUCKET:
        return parts[0], parts[1]
    return settings.MINIO_OUTPUT_BUCKET, clean


def _download_image_to_local(
    media_url: Optional[str],
    bucket: Optional[str],
    object_key: Optional[str],
    local_path: str,
) -> bool:
    """Download image to local_path from MinIO or direct HTTP."""
    if object_key:
        b = bucket or settings.MINIO_OUTPUT_BUCKET
        if minio_client.download_file(b, object_key, local_path):
            return True

    if media_url:
        b, key = _extract_s3_reference(media_url)
        if minio_client.download_file(b, key, local_path):
            return True

        if media_url.startswith("http://") or media_url.startswith("https://"):
            try:
                with httpx.Client(timeout=15.0) as client:
                    resp = client.get(media_url)
                    if resp.status_code == 200 and resp.content:
                        with open(local_path, "wb") as f:
                            f.write(resp.content)
                        return True
            except Exception as e:
                logger.warning(f"HTTP download failed for {media_url}: {e}")

    return False


def _perform_early_classification(
    request_data: dict,
) -> dict:
    media_url = request_data.get("media_url")
    bucket = request_data.get("bucket")
    object_key = request_data.get("object_key")
    sign_id = request_data.get("sign_id")
    task_id = request_data.get("task_id")

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp_file:
        tmp_path = tmp_file.name

    try:
        success = _download_image_to_local(media_url, bucket, object_key, tmp_path)
        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Could not retrieve image from provided source: media_url={media_url}, key={object_key}",
            )

        image = cv2.imread(tmp_path)
        if image is None or image.size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Downloaded image could not be decoded as a valid image",
            )

        with inference_engine._inference_lock:
            detector = model_manager.get_detector()
            classifier = model_manager.get_classifier()

            detections = []
            try:
                detections = detector.detect(
                    tmp_path,
                    conf=0.35,
                    device=config_manager.cuda_device,
                )
            except Exception as e:
                logger.warning(f"Detection step skipped or failed: {e}")

            signs = []
            best_class_id = None
            best_class_name = None
            best_standard_code = None
            best_name_vi = None
            best_confidence = 0.0
            best_detect_conf = None
            best_classify_conf = None
            best_top1 = None
            best_top5 = []
            best_all_predictions = []

            if detections and classifier is not None:
                crops = [classifier.crop_box(image, item["box_xyxy"]) for item in detections]
                class_results = classifier.classify_crops_batch(crops)
                for idx, item in enumerate(detections):
                    c_res = class_results[idx] if idx < len(class_results) else {}
                    top1 = c_res.get("top1")
                    top5 = c_res.get("top5", [])
                    all_predictions = c_res.get("all_predictions", [])
                    cid = (top1.get("class_id") if top1 else None) or c_res.get("class_id", item.get("class_id"))
                    cname = (top1.get("class_name") if top1 else None) or c_res.get("class_name", item.get("class_name"))
                    std_code = top1.get("standard_code") if top1 else None
                    n_vi = top1.get("name_vi") if top1 else None
                    c_conf = (top1.get("classify_confidence") if top1 else None) or c_res.get("classify_confidence", 0.0)
                    d_conf = item.get("confidence", 0.0)
                    conf = c_conf if c_conf > 0 else d_conf

                    sign_result = {
                        "track_id": None,
                        "class_id": cid,
                        "class_name": cname,
                        "standard_code": std_code,
                        "name_vi": n_vi,
                        "confidence": conf,
                        "detect_confidence": d_conf,
                        "classify_confidence": c_conf,
                        "top1": top1,
                        "top5": top5,
                        "all_predictions": all_predictions,
                        "box_xyxy": tuple(item["box_xyxy"]),
                        "best_frame_key": object_key or media_url or "",
                        "sign_crop_key": object_key or media_url or "",
                        "frame_index": 0,
                        "timestamp_seconds": 0.0,
                    }
                    signs.append(sign_result)

                    if conf > best_confidence:
                        best_confidence = conf
                        best_class_id = cid
                        best_class_name = cname
                        best_standard_code = std_code
                        best_name_vi = n_vi
                        best_detect_conf = d_conf
                        best_classify_conf = c_conf
                        best_top1 = top1
                        best_top5 = top5
                        best_all_predictions = all_predictions

            if not signs and classifier is not None:
                c_res = classifier.classify_crop(image)
                best_top1 = c_res.get("top1")
                best_top5 = c_res.get("top5", [])
                best_all_predictions = c_res.get("all_predictions", [])
                best_class_id = (best_top1.get("class_id") if best_top1 else None) or c_res.get("class_id")
                best_class_name = (best_top1.get("class_name") if best_top1 else None) or c_res.get("class_name")
                best_standard_code = best_top1.get("standard_code") if best_top1 else None
                best_name_vi = best_top1.get("name_vi") if best_top1 else None
                best_classify_conf = (best_top1.get("classify_confidence") if best_top1 else None) or c_res.get("classify_confidence", 0.0)
                best_confidence = best_classify_conf
                h, w = image.shape[:2]

                sign_result = {
                    "track_id": None,
                    "class_id": best_class_id,
                    "class_name": best_class_name,
                    "standard_code": best_standard_code,
                    "name_vi": best_name_vi,
                    "confidence": best_confidence,
                    "detect_confidence": 0.0,
                    "classify_confidence": best_classify_conf,
                    "top1": best_top1,
                    "top5": best_top5,
                    "all_predictions": best_all_predictions,
                    "box_xyxy": (0.0, 0.0, float(w), float(h)),
                    "best_frame_key": object_key or media_url or "",
                    "sign_crop_key": object_key or media_url or "",
                    "frame_index": 0,
                    "timestamp_seconds": 0.0,
                }
                signs.append(sign_result)

        return {
            "status": "CLASSIFIED" if best_class_id is not None else "UNKNOWN",
            "class_id": best_class_id,
            "class_name": best_class_name,
            "standard_code": best_standard_code,
            "name_vi": best_name_vi,
            "confidence": round(best_confidence, 4),
            "detect_confidence": round(best_detect_conf, 4) if best_detect_conf is not None else None,
            "classify_confidence": round(best_classify_conf, 4) if best_classify_conf is not None else None,
            "top1": best_top1,
            "top5": best_top5,
            "all_predictions": best_all_predictions,
            "sign_id": sign_id,
            "task_id": task_id,
            "media_url": media_url,
            "signs": signs,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.post(
    "/submissions/{submission_id}",
    response_model=SubmissionInferenceResponse,
    summary="Run inference for submission media stored in MinIO",
)
async def process_submission(
    submission_id: str,
    request: SubmissionInferenceRequest,
    internal_token: str = Header(alias="X-Internal-Token"),
) -> dict:
    """Execute inference synchronously; Celery owns retries and orchestration."""
    if not hmac.compare_digest(internal_token, settings.INTERNAL_API_TOKEN):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid internal token")
    media_objects = [item.model_dump() for item in request.media_objects]
    return await run_in_threadpool(
        inference_engine.process,
        submission_id,
        media_objects,
    )


def _to_yolo_box(box_xyxy: List[float], img_w: int, img_h: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    cx = min(max(((x1 + x2) / 2.0) / img_w, 0.0), 1.0)
    cy = min(max(((y1 + y2) / 2.0) / img_h, 0.0), 1.0)
    bw = min(max((x2 - x1) / img_w, 0.0), 1.0)
    bh = min(max((y2 - y1) / img_h, 0.0), 1.0)
    return (round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6))


def _resolve_test_versions_context(classifier_version_id: Optional[int]) -> Dict[str, Any]:
    with Session(sync_engine) as session:
        active_det = (
            session.query(ModelVersion)
            .filter(ModelVersion.model_type == "DETECTOR", ModelVersion.is_active == True)
            .order_by(ModelVersion.id.desc())
            .first()
        )
        active_cls = (
            session.query(ModelVersion)
            .filter(ModelVersion.model_type == "CLASSIFIER", ModelVersion.is_active == True)
            .order_by(ModelVersion.id.desc())
            .first()
        )
        active_cls_id = active_cls.id if active_cls else None
        active_sign_codes: set[str] = set()
        if active_cls_id is not None:
            active_rows = (
                session.query(ModelClass.sign_code)
                .filter(ModelClass.model_id == active_cls_id)
                .all()
            )
            active_sign_codes = {r[0] for r in active_rows if r[0]}

        target_cls = active_cls
        if classifier_version_id is not None:
            target_cls = (
                session.query(ModelVersion)
                .filter(ModelVersion.id == classifier_version_id, ModelVersion.model_type == "CLASSIFIER")
                .first()
            )
            if not target_cls:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Classifier version #{classifier_version_id} not found",
                )

        target_cls_id = target_cls.id if target_cls else None
        target_class_map: Optional[Dict[int, str]] = None
        target_class_metadata: Optional[Dict[int, Dict[str, Any]]] = None
        if target_cls_id is not None and target_cls_id != active_cls_id:
            target_rows = (
                session.query(ModelClass.class_index, ModelClass.class_name, ModelClass.sign_code)
                .filter(ModelClass.model_id == target_cls_id)
                .order_by(ModelClass.class_index.asc())
                .all()
            )
            code_meta = class_manager.get_metadata_by_sign_codes()
            target_class_map = {int(r[0]): r[1] for r in target_rows}
            target_class_metadata = {}
            for c_idx, c_name, s_code in target_rows:
                meta = code_meta.get(s_code, {}) if s_code else {}
                target_class_metadata[int(c_idx)] = {
                    "category": meta.get("category"),
                    "name_vi": meta.get("name_vi") or c_name,
                    "name_en": meta.get("name_en") or c_name,
                    "standard_code": s_code,
                }

    custom_weights = None
    custom_bias = None
    if target_cls_id is not None and target_cls_id != active_cls_id:
        try:
            custom_weights, custom_bias, _ = few_shot_manager.load_timo_weights_for_version(target_cls_id)
        except (ValueError, FileNotFoundError) as e:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

    return {
        "detector_info": {
            "version_id": active_det.id if active_det else None,
            "version_tag": active_det.version_tag if active_det else "active_detector",
            "is_active": True,
            "total_classes": None,
        },
        "classifier_info": {
            "version_id": target_cls_id,
            "version_tag": target_cls.version_tag if target_cls else "active_classifier",
            "is_active": bool(target_cls.is_active) if target_cls else True,
        },
        "active_cls_id": active_cls_id,
        "target_cls_id": target_cls_id,
        "active_sign_codes": active_sign_codes,
        "custom_weights": custom_weights,
        "custom_bias": custom_bias,
        "target_class_map": target_class_map,
        "target_class_metadata": target_class_metadata,
    }


def _to_test_candidate(
    item: Optional[Dict[str, Any]],
    is_custom_version: bool,
    active_sign_codes: set[str],
) -> InferenceTestCandidate:
    if not item:
        return InferenceTestCandidate(class_id=None, class_index=None, class_name="unknown", confidence=0.0)
    sc = item.get("standard_code")
    cls_idx = item.get("class_id")
    is_new = bool(is_custom_version and sc and active_sign_codes and sc not in active_sign_codes)
    return InferenceTestCandidate(
        class_id=cls_idx,
        class_index=cls_idx,
        class_name=item.get("class_name"),
        confidence=float(item.get("confidence", 0.0)),
        classify_confidence=item.get("classify_confidence"),
        standard_code=sc,
        name_vi=item.get("name_vi"),
        is_new_in_version=is_new,
    )


def _ensure_inference_test_table() -> None:
    global _test_table_ensured
    if _test_table_ensured:
        return
    InferenceTestRun.__table__.create(bind=sync_engine, checkfirst=True)
    _test_table_ensured = True


def _upload_test_image_to_minio(
    tmp_path: str,
    ext: str,
    content_type: Optional[str] = None,
) -> tuple[str, str]:
    if not minio_client.is_configured():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MinIO storage is not configured; cannot store test image",
        )
    resolved_ct = content_type or mimetypes.guess_type(f"file{ext}")[0] or "image/jpeg"
    object_name = f"inference-tests/{uuid.uuid4().hex}{ext}"
    ok, s3_key = minio_client.upload_file(
        tmp_path,
        object_name,
        bucket_name=settings.MINIO_OUTPUT_BUCKET,
        content_type=resolved_ct,
    )
    if not ok or not s3_key:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to upload test image to MinIO",
        )
    return s3_key, minio_client.build_public_url(s3_key)


def _save_inference_test_run(
    record_data: Dict[str, Any],
) -> Dict[str, Any]:
    _ensure_inference_test_table()
    now = datetime.now(timezone.utc)
    try:
        with Session(sync_engine) as session:
            row = InferenceTestRun(
                classifier_version_id=record_data["classifier_version_id"],
                classifier_version_tag=record_data["classifier_version_tag"],
                detector_version_id=record_data["detector_version_id"],
                detector_version_tag=record_data["detector_version_tag"],
                original_filename=record_data["original_filename"],
                s3_key=record_data["s3_key"],
                image_url=record_data["image_url"],
                image_width=record_data["image_width"],
                image_height=record_data["image_height"],
                detect_conf=record_data["detect_conf"],
                fallback_full_image=record_data["fallback_full_image"],
                status=record_data["status"],
                inference_time_ms=record_data["inference_time_ms"],
                detections_count=len(record_data["detections"]),
                detections=[d.model_dump() for d in record_data["detections"]],
                created_at=now,
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return {
                "test_id": int(row.id),
                "created_at": (row.created_at or now).isoformat(),
            }
    except Exception as e:
        minio_client.delete_object(record_data["s3_key"])
        logger.error(f"Failed to persist inference test run in DB: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save inference test result: {e}",
        )


def _serialize_inference_test_row(
    row: InferenceTestRun,
    total_classes_by_version: Dict[int, int],
    active_cls_id: Optional[int],
) -> InferenceTestResponse:
    cls_ver_id = row.classifier_version_id
    return InferenceTestResponse(
        test_id=int(row.id),
        status=row.status,
        original_filename=row.original_filename,
        s3_key=row.s3_key,
        image_url=row.image_url,
        image_width=row.image_width,
        image_height=row.image_height,
        detect_conf=row.detect_conf,
        fallback_full_image=bool(row.fallback_full_image),
        detector_version=InferenceTestVersionInfo(
            version_id=row.detector_version_id,
            version_tag=row.detector_version_tag,
            is_active=True,
            total_classes=None,
        ),
        classifier_version=InferenceTestVersionInfo(
            version_id=cls_ver_id,
            version_tag=row.classifier_version_tag,
            is_active=(cls_ver_id == active_cls_id) if cls_ver_id is not None else False,
            total_classes=total_classes_by_version.get(cls_ver_id) if cls_ver_id is not None else None,
        ),
        inference_time_ms=row.inference_time_ms,
        detections_count=row.detections_count,
        detections=row.detections or [],
        created_at=row.created_at.isoformat() if row.created_at else datetime.now(timezone.utc).isoformat(),
    )


def _perform_inference_test(
    image_bytes: bytes,
    filename: Optional[str],
    content_type: Optional[str],
    classifier_version_id: Optional[int],
    detect_conf: float,
    fallback_full_image: bool,
) -> Dict[str, Any]:
    if not image_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded image file is empty")

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file could not be decoded as a valid image",
        )

    img_h, img_w = image.shape[:2]
    ctx = _resolve_test_versions_context(classifier_version_id)
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        ext = ".jpg"

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_file:
        tmp_path = tmp_file.name
        tmp_file.write(image_bytes)

    t0 = time.perf_counter()
    try:
        with inference_engine._inference_lock:
            detector = model_manager.get_detector()
            classifier = model_manager.get_classifier()
            if detector is None or classifier is None:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Detector or classifier model is not loaded in memory",
                )

            raw_detections = detector.detect(
                tmp_path,
                conf=detect_conf,
                device=config_manager.cuda_device,
            )

            crop_items: List[Dict[str, Any]] = []
            for item in raw_detections:
                box = item.get("box_xyxy") or [0.0, 0.0, float(img_w), float(img_h)]
                crop = classifier.crop_box(image, box)
                if crop is None or crop.size == 0:
                    continue
                crop_items.append({
                    "box_xyxy": (round(float(box[0]), 2), round(float(box[1]), 2), round(float(box[2]), 2), round(float(box[3]), 2)),
                    "source": "detector",
                    "detect_confidence": round(float(item.get("confidence", 0.0)), 4),
                    "detector_label": item.get("class_name"),
                    "crop": crop,
                })

            if not crop_items and fallback_full_image:
                crop_items.append({
                    "box_xyxy": (0.0, 0.0, float(img_w), float(img_h)),
                    "source": "full_image_fallback",
                    "detect_confidence": 0.0,
                    "detector_label": None,
                    "crop": image,
                })

            batch_results: List[Dict[str, Any]] = []
            if crop_items:
                try:
                    batch_results = classifier.classify_crops_batch(
                        [c["crop"] for c in crop_items],
                        timo_weights=ctx["custom_weights"],
                        timo_bias=ctx["custom_bias"],
                        class_map=ctx["target_class_map"],
                        class_metadata=ctx["target_class_metadata"],
                    )
                except ValueError as e:
                    raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))

            total_classes = (
                len(ctx["target_class_map"])
                if ctx["target_class_map"] is not None
                else len(getattr(classifier, "_class_ids", []))
            )

        s3_key, image_url = _upload_test_image_to_minio(tmp_path, ext, content_type)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    is_custom_version = ctx["target_cls_id"] is not None and ctx["target_cls_id"] != ctx["active_cls_id"]
    active_codes = ctx["active_sign_codes"]
    detections_out: List[InferenceTestDetection] = []
    for idx, item in enumerate(crop_items):
        c_res = batch_results[idx] if idx < len(batch_results) else {}
        top1 = _to_test_candidate(c_res.get("top1"), is_custom_version, active_codes)
        top5 = [_to_test_candidate(c, is_custom_version, active_codes) for c in c_res.get("top5", [])]
        detections_out.append(
            InferenceTestDetection(
                box_xyxy=item["box_xyxy"],
                box_yolo=_to_yolo_box(list(item["box_xyxy"]), img_w, img_h),
                source=item["source"],
                detect_confidence=item["detect_confidence"],
                detector_label=item["detector_label"],
                top1=top1,
                top5=top5,
            )
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    cls_info = ctx["classifier_info"]
    cls_info["total_classes"] = total_classes
    det_info = ctx["detector_info"]
    run_status = "DETECTED" if detections_out else "NO_DETECTION"

    saved_meta = _save_inference_test_run({
        "classifier_version_id": cls_info["version_id"],
        "classifier_version_tag": cls_info["version_tag"],
        "detector_version_id": det_info["version_id"],
        "detector_version_tag": det_info["version_tag"],
        "original_filename": filename,
        "s3_key": s3_key,
        "image_url": image_url,
        "image_width": img_w,
        "image_height": img_h,
        "detect_conf": detect_conf,
        "fallback_full_image": fallback_full_image,
        "status": run_status,
        "inference_time_ms": elapsed_ms,
        "detections": detections_out,
    })

    logger.info(
        f"Inference test #{saved_meta['test_id']} completed in {elapsed_ms}ms "
        f"(classifier_version_id={cls_info['version_id']}, detections={len(detections_out)}, s3_key={s3_key})"
    )
    return {
        "test_id": saved_meta["test_id"],
        "status": run_status,
        "original_filename": filename,
        "s3_key": s3_key,
        "image_url": image_url,
        "image_width": img_w,
        "image_height": img_h,
        "detect_conf": detect_conf,
        "fallback_full_image": fallback_full_image,
        "detector_version": InferenceTestVersionInfo(**det_info),
        "classifier_version": InferenceTestVersionInfo(**cls_info),
        "inference_time_ms": elapsed_ms,
        "detections_count": len(detections_out),
        "detections": detections_out,
        "created_at": saved_meta["created_at"],
    }


def _list_inference_test_history(
    classifier_version_id: Optional[int],
    limit: int,
    offset: int,
) -> Dict[str, Any]:
    _ensure_inference_test_table()
    with Session(sync_engine) as session:
        q = session.query(InferenceTestRun)
        if classifier_version_id is not None:
            q = q.filter(InferenceTestRun.classifier_version_id == classifier_version_id)
        total = q.count()
        rows = (
            q.order_by(InferenceTestRun.created_at.desc(), InferenceTestRun.id.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        active_cls = (
            session.query(ModelVersion.id)
            .filter(ModelVersion.model_type == "CLASSIFIER", ModelVersion.is_active == True)
            .order_by(ModelVersion.id.desc())
            .first()
        )
        active_cls_id = int(active_cls[0]) if active_cls else None
        ver_ids = {r.classifier_version_id for r in rows if r.classifier_version_id is not None}
        total_classes_by_version: Dict[int, int] = {}
        if ver_ids:
            counts = (
                session.query(ModelClass.model_id, func.count(ModelClass.id))
                .filter(ModelClass.model_id.in_(ver_ids))
                .group_by(ModelClass.model_id)
                .all()
            )
            total_classes_by_version = {int(mid): int(cnt) for mid, cnt in counts}

    items = [
        _serialize_inference_test_row(r, total_classes_by_version, active_cls_id)
        for r in rows
    ]
    return {"total": total, "items": items}


def _get_inference_test_by_id(test_id: int) -> InferenceTestResponse:
    _ensure_inference_test_table()
    with Session(sync_engine) as session:
        row = session.query(InferenceTestRun).filter(InferenceTestRun.id == test_id).first()
        if not row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Inference test run #{test_id} not found",
            )
        active_cls = (
            session.query(ModelVersion.id)
            .filter(ModelVersion.model_type == "CLASSIFIER", ModelVersion.is_active == True)
            .order_by(ModelVersion.id.desc())
            .first()
        )
        active_cls_id = int(active_cls[0]) if active_cls else None
        total_classes_by_version: Dict[int, int] = {}
        if row.classifier_version_id is not None:
            cnt = (
                session.query(func.count(ModelClass.id))
                .filter(ModelClass.model_id == row.classifier_version_id)
                .scalar()
            )
            total_classes_by_version[row.classifier_version_id] = int(cnt or 0)
    return _serialize_inference_test_row(row, total_classes_by_version, active_cls_id)


def _delete_inference_test_by_id(test_id: int) -> Dict[str, Any]:
    _ensure_inference_test_table()
    with Session(sync_engine) as session:
        row = session.query(InferenceTestRun).filter(InferenceTestRun.id == test_id).first()
        if not row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Inference test run #{test_id} not found",
            )
        s3_key = row.s3_key
        session.delete(row)
        session.commit()
    if s3_key:
        minio_client.delete_object(s3_key)
    return {"deleted": True, "test_id": test_id}


@router.post(
    "/test",
    response_model=InferenceTestResponse,
    summary="Run detector + classifier inference on an uploaded test image and persist to MinIO & AI DB",
)
async def test_inference_upload(
    file: UploadFile = File(..., description="Traffic sign image file to test"),
    classifier_version_id: Optional[int] = Form(None, description="Classifier version ID to test (defaults to active version)"),
    detect_conf: float = Form(0.35, ge=0.05, le=0.95, description="YOLO detector confidence threshold"),
    fallback_full_image: bool = Form(False, description="Classify full image when YOLO detects zero boxes"),
) -> dict:
    image_bytes = await file.read()
    return await run_in_threadpool(
        _perform_inference_test,
        image_bytes,
        file.filename,
        file.content_type,
        classifier_version_id,
        detect_conf,
        fallback_full_image,
    )


@router.get(
    "/test/history",
    response_model=InferenceTestHistoryResponse,
    summary="List saved test inference runs",
)
async def list_inference_test_history(
    classifier_version_id: Optional[int] = Query(None, description="Filter by tested classifier version ID"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    return await run_in_threadpool(_list_inference_test_history, classifier_version_id, limit, offset)


@router.get(
    "/test/history/{test_id}",
    response_model=InferenceTestResponse,
    summary="Get a single saved test inference run",
)
async def get_inference_test_history_detail(test_id: int):
    return await run_in_threadpool(_get_inference_test_by_id, test_id)


@router.delete(
    "/test/history/{test_id}",
    summary="Delete a saved test inference run and its MinIO image",
)
async def delete_inference_test_history_item(test_id: int):
    return await run_in_threadpool(_delete_inference_test_by_id, test_id)


@router.post(
    "/early-classification",
    response_model=EarlyClassificationResponse,
    summary="Run early classification for revalidated or changed sign images",
)
async def early_classification(
    request: EarlyClassificationRequest,
    internal_token: Optional[str] = Header(None, alias="X-Internal-Token"),
) -> dict:
    """Perform early classification on revalidated/changed traffic sign images."""
    if internal_token and not hmac.compare_digest(internal_token, settings.INTERNAL_API_TOKEN):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid internal token")
    return await run_in_threadpool(
        _perform_early_classification,
        request.model_dump(),
    )

