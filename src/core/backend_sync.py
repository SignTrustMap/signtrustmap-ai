import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from loguru import logger
import requests
from sqlalchemy import update
from sqlalchemy.orm import Session

from src.core.config import settings
from src.infrastructure.db import sync_engine
from src.infrastructure.models import CandidateEmbedding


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


def sync_verified_candidates_from_backend(timeout: int = 15) -> Dict[str, Any]:
    """Fetches verified candidates from NestJS backend and updates local cache and DB keys."""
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
    s3_updates: List[Dict[str, str]] = []
    for item in items:
        cid = str(item.get("candidateId") or "").strip()
        sign_code = item.get("signCode")
        if not cid or not sign_code:
            continue
        s3_key = _normalize_s3_key(item.get("s3Key"))
        new_cache[cid] = {
            "sign_code": sign_code,
            "sign_type_id": item.get("signTypeId"),
            "name_vi": item.get("nameVi"),
            "name_en": item.get("nameEn"),
            "category": item.get("category"),
            "verified_at": item.get("verifiedAt"),
            "s3_key": s3_key,
        }
        if s3_key:
            s3_updates.append({"candidate_id": cid, "s3_key": s3_key})

    cache_path = _verified_cache_path()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(new_cache, f, ensure_ascii=False, indent=2)
    tmp_path.replace(cache_path)

    updated_db_rows = 0
    if s3_updates:
        with Session(sync_engine) as session:
            for row in s3_updates:
                res = session.execute(
                    update(CandidateEmbedding)
                    .where(CandidateEmbedding.candidate_id == row["candidate_id"])
                    .values(s3_key=row["s3_key"])
                )
                updated_db_rows += res.rowcount or 0
            session.commit()

    logger.info(
        f"Synced {len(new_cache)} verified candidates from backend "
        f"(updated {updated_db_rows} CandidateEmbedding s3_key rows)"
    )
    return {
        "synced": True,
        "total_verified": len(new_cache),
        "updated_db_rows": updated_db_rows,
    }


def fetch_catalog_support_shots_from_backend(timeout: int = 15) -> Optional[Dict[str, List[Dict[str, Any]]]]:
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
        s3_key = _normalize_s3_key(item.get("imageUrl"))
        if not sign_code or not s3_key:
            continue
        grouped.setdefault(sign_code, []).append({
            "s3_key": s3_key,
            "role": item.get("role") or "MEDOID",
            "is_pinned": bool(item.get("isPinned", False)),
            "is_primary": bool(item.get("isPrimary", False)),
            "sharpness": item.get("sharpness"),
        })

    logger.info(f"Fetched catalog support shots for {len(grouped)} sign classes from backend")
    return grouped
