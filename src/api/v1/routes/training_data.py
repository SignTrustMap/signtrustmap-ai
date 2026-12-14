from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
from fastapi import APIRouter, Depends, HTTPException, Query, status
from loguru import logger
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas.models import (
    AddedClassDiffItem,
    ChangedClassDiffItem,
    ClassDistributionDiffResponse,
    ClassDistributionItem,
    ClassDistributionResponse,
    ClassifierPoolStatus,
    DetectorPoolStatus,
    RemovedClassDiffItem,
    TrainingDataStatusResponse,
)
from src.core.backend_sync import (
    fetch_catalog_support_shots_from_backend,
    load_catalog_support_shots_cache,
    sync_verified_candidates_from_backend,
)
from src.core.config_manager import config_manager
from src.infrastructure.db import get_async_db
from src.infrastructure.minio_client import minio_client
from src.infrastructure.models import (
    CandidateEmbedding,
    ModelClass,
    ModelVersion,
    SupportShot,
)

router = APIRouter(tags=["Training Data"])


def _load_catalog() -> List[Dict[str, Any]]:
    base_dir = Path(__file__).resolve().parent.parent.parent.parent.parent
    cat_file = base_dir / "configs" / "vietnam_traffic_sign_catalog.json"
    if cat_file.exists():
        try:
            with open(cat_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read catalog file: {e}")
    return []


def _load_verified_cache() -> Dict[str, Any]:
    base_dir = Path(__file__).resolve().parent.parent.parent.parent.parent
    cache_file = base_dir / "working" / "data" / "verified_signs_cache.json"
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read verified cache: {e}")
    return {}


def _safe_public_url(s3_key: Optional[str], fallback_url: Optional[str] = None) -> Optional[str]:
    if fallback_url and str(fallback_url).startswith(("http://", "https://")):
        return str(fallback_url)
    if not s3_key:
        return None
    clean = str(s3_key).strip()
    if clean.startswith(("http://", "https://")):
        return clean
    try:
        return minio_client.build_public_url(clean)
    except Exception:
        return None


def _build_sign_metadata(
    catalog: List[Dict[str, Any]],
    verified_map: Dict[str, Any],
    catalog_shots_map: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Dict[str, str]]:
    sign_meta: Dict[str, Dict[str, str]] = {}
    for item in catalog:
        sc = item.get("signCode")
        if sc and sc not in sign_meta:
            sign_meta[sc] = {
                "name_vi": item.get("nameVi") or "",
                "name_en": item.get("nameEn") or "",
            }
    for sc, shots in catalog_shots_map.items():
        if not sc or not isinstance(shots, list) or not shots:
            continue
        first_shot = shots[0] if isinstance(shots[0], dict) else {}
        existing = sign_meta.get(sc, {})
        sign_meta[sc] = {
            "name_vi": first_shot.get("name_vi") or existing.get("name_vi", ""),
            "name_en": first_shot.get("name_en") or existing.get("name_en", ""),
        }
    for item in verified_map.values():
        sc = item.get("sign_code")
        if not sc:
            continue
        existing = sign_meta.get(sc, {})
        sign_meta[sc] = {
            "name_vi": existing.get("name_vi") or item.get("name_vi") or "",
            "name_en": existing.get("name_en") or item.get("name_en") or "",
        }
    return sign_meta


def _collect_added_classes(
    model_sign_codes: set[str],
    verified_counts: Dict[str, int],
    verified_map: Dict[str, Any],
    catalog_shots_map: Dict[str, List[Dict[str, Any]]],
    sign_meta: Dict[str, Dict[str, str]],
    include_catalog_shots: bool = True,
) -> List[AddedClassDiffItem]:
    verified_preview_by_code: Dict[str, Optional[str]] = {}
    for item in verified_map.values():
        sc = item.get("sign_code")
        if sc and sc not in verified_preview_by_code and item.get("s3_key"):
            verified_preview_by_code[sc] = _safe_public_url(item.get("s3_key"))

    candidate_codes = set(verified_counts.keys())
    if include_catalog_shots:
        candidate_codes.update(catalog_shots_map.keys())

    added_classes: List[AddedClassDiffItem] = []
    for sc in candidate_codes:
        if sc in model_sign_codes:
            continue
        verified_cnt = verified_counts.get(sc, 0)
        raster_shots = []
        if include_catalog_shots:
            raster_shots = [
                s
                for s in catalog_shots_map.get(sc, [])
                if isinstance(s, dict) and s.get("s3_key") and not str(s["s3_key"]).lower().endswith(".svg")
            ]
        support_cnt = len(raster_shots)
        if verified_cnt <= 0 and support_cnt <= 0:
            continue

        if verified_cnt > 0 and support_cnt > 0:
            source = "both"
        elif support_cnt > 0:
            source = "support_shot"
        else:
            source = "verified_candidate"

        preview_url = None
        for s in raster_shots:
            preview_url = _safe_public_url(s.get("s3_key"), s.get("image_url"))
            if preview_url:
                break
        if not preview_url:
            preview_url = verified_preview_by_code.get(sc)

        meta = sign_meta.get(sc, {})
        added_classes.append(
            AddedClassDiffItem(
                sign_code=sc,
                name_vi=meta.get("name_vi", ""),
                name_en=meta.get("name_en", ""),
                current_verified_count=verified_cnt,
                support_shot_count=support_cnt,
                source=source,
                preview_image_url=preview_url,
            )
        )

    added_classes.sort(key=lambda x: (-(x.current_verified_count + x.support_shot_count), x.sign_code))
    return added_classes


@router.post("/sync")
async def sync_training_data_from_backend():
    result = sync_verified_candidates_from_backend()
    if not result.get("synced"):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to sync training data from backend: {result.get('reason', 'unknown error')}",
        )
    catalog_shots = fetch_catalog_support_shots_from_backend(persist_cache=True)
    return {
        **result,
        "total_catalog_support_classes": len(catalog_shots) if catalog_shots is not None else 0,
    }


@router.get("/status", response_model=TrainingDataStatusResponse)
async def get_training_data_status(db: AsyncSession = Depends(get_async_db)):
    logger.debug("Retrieving unified training data status")
    v_stmt = select(ModelVersion).where(ModelVersion.is_active == True)
    v_res = await db.execute(v_stmt)
    active_versions = v_res.scalars().all()

    active_cls = next((v for v in active_versions if v.model_type == "CLASSIFIER"), None)
    active_det = next((v for v in active_versions if v.model_type == "DETECTOR"), None)

    verified_map = _load_verified_cache()
    total_verified = len(verified_map)

    active_cls_cutoff = active_cls.created_at if active_cls and active_cls.created_at else None

    new_verified_crops = 0
    affected_codes = set()

    for item in verified_map.values():
        v_at_str = item.get("verified_at") or item.get("created_at")
        if not v_at_str:
            if active_cls_cutoff is None:
                new_verified_crops += 1
                sc = item.get("sign_code")
                if sc:
                    affected_codes.add(sc)
            continue
        try:
            v_at = datetime.fromisoformat(v_at_str.replace("Z", "+00:00"))
            if active_cls_cutoff is None or v_at > active_cls_cutoff:
                new_verified_crops += 1
                sc = item.get("sign_code")
                if sc:
                    affected_codes.add(sc)
        except Exception:
            continue

    active_cls_used_samples: Optional[int] = None
    if active_cls and active_cls.phases:
        for phase in active_cls.phases:
            if isinstance(phase, dict) and phase.get("phase") == "PREPARING_DATASET":
                details = phase.get("details") or {}
                if "new_verified_samples" in details:
                    active_cls_used_samples = int(details["new_verified_samples"])
                    break
    elif active_cls and active_cls.version_tag == "mobileclip_s2":
        active_cls_used_samples = 0
    elif active_cls and active_cls.note:
        note_match = re.search(r"(\d+)\s+samples", active_cls.note)
        if note_match:
            active_cls_used_samples = int(note_match.group(1))

    if active_cls_used_samples is not None:
        count_based_new = max(0, total_verified - active_cls_used_samples)
        if count_based_new > new_verified_crops:
            new_verified_crops = count_based_new

    cfg_cls_thresh = int(config_manager.get("active_learning.min_samples_classifier", 50))
    cfg_det_thresh = int(config_manager.get("active_learning.min_samples_detector", 50))

    timo_cfg = config_manager.get("timo", {})
    supp_cfg = config_manager.get("few_shot_support", {})
    current_cls_hyperparams = {
        "alpha": float(timo_cfg.get("alpha", 250.0)),
        "beta": float(timo_cfg.get("beta", 0.8)),
        "min_shots_per_class": int(supp_cfg.get("min_shots_per_class", 8)),
        "shots_per_class": int(supp_cfg.get("shots_per_class", 16)),
        "num_anchors": int(supp_cfg.get("num_anchors", 4)),
        "num_medoids": int(supp_cfg.get("num_medoids", 12)),
        "min_sharpness": float(supp_cfg.get("min_sharpness", 15.0)),
    }

    current_det_hyperparams = {
        "epochs": 100,
        "batch_size": 16,
        "imgsz": 640,
    }

    active_cls_id = active_cls.id if active_cls else None
    if active_cls_id is not None:
        active_class_stmt = select(ModelClass.sign_code).where(ModelClass.model_id == active_cls_id)
        active_class_res = await db.execute(active_class_stmt)
        active_sign_codes = {r[0] for r in active_class_res.fetchall() if r[0]}
    else:
        active_sign_codes = set()

    verified_counts_by_code: Dict[str, int] = {}
    for item in verified_map.values():
        sc = item.get("sign_code")
        if sc:
            verified_counts_by_code[sc] = verified_counts_by_code.get(sc, 0) + 1

    catalog_shots_map = load_catalog_support_shots_cache()
    sign_meta = _build_sign_metadata(_load_catalog(), verified_map, catalog_shots_map)
    new_classes = _collect_added_classes(
        model_sign_codes=active_sign_codes,
        verified_counts=verified_counts_by_code,
        verified_map=verified_map,
        catalog_shots_map=catalog_shots_map,
        sign_meta=sign_meta,
        include_catalog_shots=True,
    )
    affected_codes.update(item.sign_code for item in new_classes)

    cls_status = ClassifierPoolStatus(
        active_version_id=active_cls_id,
        active_version_tag=active_cls.version_tag if active_cls else "mobileclip_s2",
        total_verified_crops_in_ai_db=total_verified,
        new_verified_crops_since_active_model=new_verified_crops,
        affected_classes_count=len(affected_codes),
        min_samples_threshold=cfg_cls_thresh,
        is_eligible_for_rebuild=new_verified_crops >= cfg_cls_thresh,
        new_classes_count=len(new_classes),
        new_classes=new_classes,
        current_hyperparams=current_cls_hyperparams,
    )

    det_status = DetectorPoolStatus(
        active_version_id=active_det.id if active_det else 1,
        active_version_tag=active_det.version_tag if active_det else "yolo26n_vtsdb_mtsd_dfg",
        data_source="backend_survey_submissions",
        distinct_full_frames_count=total_verified,
        total_bounding_box_annotations=total_verified,
        min_samples_threshold=cfg_det_thresh,
        is_eligible_for_retrain=total_verified >= cfg_det_thresh,
        current_hyperparams=current_det_hyperparams,
    )

    return TrainingDataStatusResponse(
        status="SUCCESS",
        total_verified_signs_platform=total_verified,
        classifier_pool=cls_status,
        detector_pool=det_status,
    )


@router.get("/class-distribution", response_model=ClassDistributionResponse)
async def get_class_distribution():
    logger.debug("Retrieving full catalog class distribution")
    catalog = _load_catalog()
    verified_map = _load_verified_cache()

    code_counts: Dict[str, int] = {}
    for item in verified_map.values():
        sc = item.get("sign_code")
        if sc:
            code_counts[sc] = code_counts.get(sc, 0) + 1

    distribution = []
    classes_with_signs = 0
    for sign in catalog:
        sc = sign.get("signCode", "")
        cnt = code_counts.get(sc, 0)
        if cnt > 0:
            classes_with_signs += 1
        cat_info = sign.get("category", {})
        cat_code = cat_info.get("code") if isinstance(cat_info, dict) else "UNKNOWN"
        distribution.append(
            ClassDistributionItem(
                class_id=sign.get("id", 0),
                sign_code=sc,
                name_vi=sign.get("nameVi") or "",
                name_en=sign.get("nameEn") or "",
                category=cat_code or "UNKNOWN",
                verified_count=cnt,
            )
        )

    distribution.sort(key=lambda x: (x.verified_count == 0, -x.verified_count, x.sign_code))

    return ClassDistributionResponse(
        status="SUCCESS",
        total_catalog_classes=len(catalog),
        classes_with_verified_signs=classes_with_signs,
        distribution=distribution,
    )


@router.get("/class-distribution/diff", response_model=ClassDistributionDiffResponse)
async def get_class_distribution_diff(
    compare_with_version_id: Optional[int] = Query(None, description="Model version ID to compare against (base model, defaults to active)"),
    target_version_id: Optional[int] = Query(None, description="Target model version ID to compare against (defaults to current pool)"),
    db: AsyncSession = Depends(get_async_db),
):
    base_id = compare_with_version_id
    if base_id is None:
        stmt = select(ModelVersion.id).where(ModelVersion.model_type == "CLASSIFIER", ModelVersion.is_active == True)
        res = await db.execute(stmt)
        base_id = res.scalar_one_or_none() or 2

    base_stmt = select(ModelVersion).where(ModelVersion.id == base_id)
    base_res = await db.execute(base_stmt)
    base_version = base_res.scalar_one_or_none()
    if not base_version:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model version #{base_id} not found",
        )

    target_version = None
    if target_version_id is not None:
        t_stmt = select(ModelVersion).where(ModelVersion.id == target_version_id)
        t_res = await db.execute(t_stmt)
        target_version = t_res.scalar_one_or_none()
        if not target_version:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Target model version #{target_version_id} not found",
            )

    base_cutoff = base_version.created_at
    target_cutoff = target_version.created_at if target_version else None

    class_stmt = select(ModelClass.sign_code, ModelClass.class_name).where(ModelClass.model_id == base_id)
    class_res = await db.execute(class_stmt)
    model_classes = {r[0]: r[1] for r in class_res.fetchall()}

    verified_map = _load_verified_cache()
    catalog_shots_map = load_catalog_support_shots_cache()
    sign_meta = _build_sign_metadata(_load_catalog(), verified_map, catalog_shots_map)

    base_counts: Dict[str, int] = {}
    target_counts: Dict[str, int] = {}

    for item in verified_map.values():
        sc = item.get("sign_code")
        if not sc:
            continue

        v_at_str = item.get("verified_at") or item.get("created_at")
        v_at = None
        if v_at_str:
            try:
                v_at = datetime.fromisoformat(v_at_str.replace("Z", "+00:00"))
            except Exception:
                pass

        if v_at is not None and base_cutoff is not None:
            if v_at <= base_cutoff:
                base_counts[sc] = base_counts.get(sc, 0) + 1
        elif base_cutoff is None:
            base_counts[sc] = base_counts.get(sc, 0) + 1

        if target_cutoff is not None:
            if v_at is not None and v_at <= target_cutoff:
                target_counts[sc] = target_counts.get(sc, 0) + 1
        else:
            target_counts[sc] = target_counts.get(sc, 0) + 1

    added_classes = _collect_added_classes(
        model_sign_codes=set(model_classes.keys()),
        verified_counts=target_counts,
        verified_map=verified_map,
        catalog_shots_map=catalog_shots_map,
        sign_meta=sign_meta,
        include_catalog_shots=(target_version_id is None),
    )
    removed_classes = []
    changed_classes = []
    unchanged_count = 0

    for sc in model_classes:
        prev_cnt = base_counts.get(sc, 0)
        curr_cnt = target_counts.get(sc, 0)
        meta = sign_meta.get(sc, {})

        if curr_cnt == 0 and prev_cnt > 0:
            removed_classes.append(
                RemovedClassDiffItem(
                    sign_code=sc,
                    name_vi=meta.get("name_vi", model_classes[sc]),
                    name_en=meta.get("name_en", model_classes[sc]),
                    previous_samples_count=prev_cnt,
                )
            )
        elif curr_cnt != prev_cnt:
            changed_classes.append(
                ChangedClassDiffItem(
                    sign_code=sc,
                    name_vi=meta.get("name_vi", model_classes[sc]),
                    name_en=meta.get("name_en", model_classes[sc]),
                    previous_samples_count=prev_cnt,
                    current_samples_count=curr_cnt,
                    delta_samples=curr_cnt - prev_cnt,
                )
            )
        else:
            unchanged_count += 1

    changed_classes.sort(key=lambda x: -abs(x.delta_samples))

    return ClassDistributionDiffResponse(
        status="SUCCESS",
        compared_with_version_id=base_id,
        compared_version_tag=base_version.version_tag,
        target_version_id=target_version.id if target_version else None,
        target_version_tag=target_version.version_tag if target_version else "current_pool",
        total_classes_in_compared_model=len(model_classes),
        added_classes=added_classes,
        removed_classes=removed_classes,
        changed_classes=changed_classes,
        unchanged_classes_count=unchanged_count,
    )
