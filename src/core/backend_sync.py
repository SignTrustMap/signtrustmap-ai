from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from loguru import logger
import numpy as np
from PIL import Image
import requests
from sqlalchemy import select, update
from sqlalchemy.orm import Session
import torch

from src.core.config import settings
from src.infrastructure.db import sync_engine
from src.infrastructure.minio_client import minio_client
from src.infrastructure.models import CandidateEmbedding, ModelClass, ModelVersion, SupportShot


def _normalize_s3_key(url_or_key: Optional[str]) -> Optional[str]:
    if not url_or_key:
        return None
    clean = url_or_key.strip()
    if clean.startswith(("http://", "https://")):
        path = urlparse(clean).path.lstrip("/")
        return path or None
    return clean.lstrip("/")


def _verified_cache_path() -> Path:
    base_dir = Path(__file__).resolve().parent.parent.parent
    return base_dir / "working" / "data" / "verified_signs_cache.json"


def _catalog_shots_cache_path() -> Path:
    base_dir = Path(__file__).resolve().parent.parent.parent
    return base_dir / "working" / "data" / "catalog_support_shots_cache.json"


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def load_catalog_support_shots_cache() -> Dict[str, List[Dict[str, Any]]]:
    cache_path = _catalog_shots_cache_path()
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception as e:
            logger.warning(f"Failed to read catalog support shots cache: {e}")
    return {}


def compute_embedding_from_s3_key(s3_key: str) -> Optional[np.ndarray]:
    """Downloads a raster image from MinIO/HTTP and computes its normalized MobileCLIP embedding."""
    clean_key = (s3_key or "").strip().lstrip("/")
    if not clean_key or clean_key.lower().endswith(".svg"):
        return None

    if minio_client.is_configured():
        raw_bytes = minio_client.get_object_bytes(clean_key)
    else:
        raw_bytes = None
        try:
            public_url = minio_client.build_public_url(clean_key)
            resp = requests.get(public_url, timeout=10)
            if resp.status_code == 200:
                raw_bytes = resp.content
        except Exception as e:
            logger.warning(f"HTTP fallback failed for '{clean_key}': {e}")

    if not raw_bytes:
        return None

    try:
        from src.core.model_manager import model_manager

        pil_img = Image.open(BytesIO(raw_bytes)).convert("RGB")
        clf = model_manager.get_classifier()
        with torch.no_grad():
            img_tensor = clf.preprocess(pil_img).unsqueeze(0).to(clf.device)
            feats = clf.model.encode_image(img_tensor)
            feats = feats / torch.clamp(feats.norm(dim=-1, keepdim=True), min=1e-8)
            return feats.squeeze(0).detach().cpu().numpy().astype(np.float32)
    except Exception as e:
        logger.warning(f"Failed to compute embedding for '{clean_key}': {e}")
        return None


def sync_verified_candidates_from_backend(timeout: int = 15) -> Dict[str, Any]:
    """Fetches verified candidates from NestJS backend and updates local cache and DB rows."""
    base_url = (settings.BACKEND_API_URL or "").strip().rstrip("/")
    if not base_url:
        return {"synced": False, "reason": "BACKEND_API_URL is not configured"}

    url = f"{base_url}/api/v1/reviews/internal/verified-candidates"
    headers = {"x-internal-token": settings.INTERNAL_API_TOKEN}

    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            logger.warning(f"Backend verified-candidates sync returned HTTP {resp.status_code}: {resp.text[:200]}")
            return {"synced": False, "status_code": resp.status_code, "reason": resp.text[:200]}

        payload = resp.json()
        items = payload.get("items", [])
    except Exception as e:
        logger.warning(f"Failed to sync verified candidates from backend ({url}): {e}")
        return {"synced": False, "reason": str(e)}

    new_cache: Dict[str, Any] = {}
    synced_rows: List[Dict[str, Any]] = []
    for item in items:
        cid = str(item.get("candidateId") or "").strip()
        sign_code = item.get("signCode")
        if not cid or not sign_code:
            continue
        s3_key = _normalize_s3_key(item.get("s3Key"))
        verified_at_str = item.get("verifiedAt")
        new_cache[cid] = {
            "sign_code": sign_code,
            "sign_type_id": item.get("signTypeId"),
            "name_vi": item.get("nameVi"),
            "name_en": item.get("nameEn"),
            "category": item.get("category"),
            "verified_at": verified_at_str,
            "s3_key": s3_key,
        }
        if s3_key:
            synced_rows.append({
                "candidate_id": cid,
                "s3_key": s3_key,
                "verified_at": verified_at_str,
            })

    _atomic_write_json(_verified_cache_path(), new_cache)

    updated_db_rows = 0
    inserted_db_rows = 0
    if synced_rows:
        with Session(sync_engine) as session:
            existing_cids = {
                str(r[0])
                for r in session.execute(select(CandidateEmbedding.candidate_id)).all()
            }
            for row in synced_rows:
                cid = row["candidate_id"]
                if cid in existing_cids:
                    res = session.execute(
                        update(CandidateEmbedding)
                        .where(CandidateEmbedding.candidate_id == cid)
                        .values(s3_key=row["s3_key"])
                    )
                    updated_db_rows += res.rowcount or 0
                else:
                    emb_arr = compute_embedding_from_s3_key(row["s3_key"])
                    if emb_arr is not None:
                        created_dt = datetime.now(timezone.utc)
                        if row["verified_at"]:
                            try:
                                created_dt = datetime.fromisoformat(row["verified_at"].replace("Z", "+00:00"))
                            except ValueError:
                                pass
                        session.add(CandidateEmbedding(
                            candidate_id=cid,
                            s3_key=row["s3_key"],
                            embedding=emb_arr.tolist(),
                            created_at=created_dt,
                        ))
                        inserted_db_rows += 1
            session.commit()

    logger.info(
        f"Synced {len(new_cache)} verified candidates from backend "
        f"(updated={updated_db_rows}, embedded_new={inserted_db_rows})"
    )
    return {
        "synced": True,
        "total_verified": len(new_cache),
        "updated_db_rows": updated_db_rows,
        "inserted_db_rows": inserted_db_rows,
    }


def fetch_catalog_support_shots_from_backend(
    timeout: int = 15,
    persist_cache: bool = True,
) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """Fetches all active REAL_PHOTO catalog support shots grouped by sign_code."""
    base_url = (settings.BACKEND_API_URL or "").strip().rstrip("/")
    if not base_url:
        return None

    url = f"{base_url}/api/v1/catalog/internal/support-shots"
    headers = {"x-internal-token": settings.INTERNAL_API_TOKEN}

    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            logger.warning(f"Backend catalog support-shots sync returned HTTP {resp.status_code}: {resp.text[:200]}")
            return None

        items = resp.json().get("items", [])
    except Exception as e:
        logger.warning(f"Failed to fetch catalog support shots from backend ({url}): {e}")
        return None

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for item in items:
        sign_code = item.get("signCode")
        raw_image_url = item.get("imageUrl")
        s3_key = _normalize_s3_key(raw_image_url)
        if not sign_code or not s3_key:
            continue
        grouped.setdefault(sign_code, []).append({
            "s3_key": s3_key,
            "image_url": raw_image_url if isinstance(raw_image_url, str) and raw_image_url.startswith(("http://", "https://")) else None,
            "role": item.get("role") or "MEDOID",
            "is_pinned": bool(item.get("isPinned", False)),
            "is_primary": bool(item.get("isPrimary", False)),
            "sharpness": item.get("sharpness"),
            "name_en": item.get("nameEn"),
            "name_vi": item.get("nameVi"),
            "slug": item.get("slug"),
        })

    if persist_cache:
        _atomic_write_json(_catalog_shots_cache_path(), grouped)

    logger.info(f"Fetched catalog support shots for {len(grouped)} sign classes from backend")
    return grouped


def sync_classifier_support_shots_to_backend(
    version_id: Optional[int] = None,
    replace_unpinned: bool = True,
    timeout: int = 20,
) -> Dict[str, Any]:
    """Pushes active or specified classifier version support shots back to NestJS catalog."""
    base_url = (settings.BACKEND_API_URL or "").strip().rstrip("/")
    if not base_url:
        logger.warning("Skipping backend support-shots sync: BACKEND_API_URL is not configured")
        return {"synced": False, "reason": "BACKEND_API_URL_not_configured"}

    with Session(sync_engine) as session:
        if version_id is not None:
            target_version = (
                session.query(ModelVersion)
                .filter(ModelVersion.id == version_id, ModelVersion.model_type == "CLASSIFIER")
                .first()
            )
        else:
            target_version = (
                session.query(ModelVersion)
                .filter(ModelVersion.model_type == "CLASSIFIER", ModelVersion.is_active == True)
                .order_by(ModelVersion.id.desc())
                .first()
            )

        if not target_version:
            logger.warning(f"Skipping backend support-shots sync: classifier version #{version_id} not found")
            return {"synced": False, "reason": "classifier_version_not_found"}

        resolved_version_id = int(target_version.id)
        resolved_version_tag = str(target_version.version_tag)

        rows = session.execute(
            select(ModelClass.sign_code, SupportShot.role, SupportShot.s3_key)
            .join(ModelClass, SupportShot.class_id == ModelClass.id)
            .where(SupportShot.model_id == resolved_version_id)
            .order_by(ModelClass.class_index.asc(), SupportShot.id.asc())
        ).fetchall()

    grouped: Dict[str, List[Dict[str, str]]] = {}
    for sign_code, role, s3_key in rows:
        if not sign_code or not s3_key:
            continue
        clean_code = str(sign_code).strip()
        if not clean_code:
            continue
        norm_role = "ANCHOR" if str(role or "").upper() == "ANCHOR" else "MEDOID"
        public_url = minio_client.build_public_url(s3_key)
        grouped.setdefault(clean_code, []).append({
            "imageUrl": public_url,
            "role": norm_role,
        })

    payload = {
        "versionId": resolved_version_id,
        "versionTag": resolved_version_tag,
        "replaceUnpinned": bool(replace_unpinned),
        "classes": [
            {"signCode": code, "shots": shots}
            for code, shots in grouped.items()
        ],
    }

    url = f"{base_url}/api/v1/catalog/internal/support-shots/sync"
    headers = {"x-internal-token": settings.INTERNAL_API_TOKEN}

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code not in (200, 201):
            logger.warning(
                f"Backend support-shots sync returned HTTP {resp.status_code} for {resolved_version_tag}#{resolved_version_id}: {resp.text[:300]}"
            )
            return {
                "synced": False,
                "status_code": resp.status_code,
                "reason": resp.text[:300],
            }
        data = resp.json()
        logger.info(
            f"Synced {len(grouped)} classes from {resolved_version_tag}#{resolved_version_id} to backend "
            f"(inserted={data.get('insertedCount', 0)}, updated={data.get('updatedCount', 0)}, "
            f"deleted={data.get('deletedUnpinnedCount', 0)}, skipped={len(data.get('skippedCodes', []))})"
        )
        return {"synced": True, **data}
    except Exception as e:
        logger.warning(f"Failed to sync support shots to backend ({url}): {e}")
        return {"synced": False, "reason": str(e)}
