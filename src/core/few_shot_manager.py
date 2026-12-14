from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
from loguru import logger
import numpy as np
from scipy.spatial.distance import cdist
from sqlalchemy import func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session
import torch

from src.core.backend_sync import (
    compute_embedding_from_s3_key,
    fetch_catalog_support_shots_from_backend,
    sync_classifier_support_shots_to_backend,
    sync_verified_candidates_from_backend,
)
from src.core.class_manager import class_manager
from src.core.config import settings
from src.core.config_manager import ConfigManager
from src.core.evaluator import evaluator
from src.infrastructure.db import sync_engine
from src.infrastructure.minio_client import minio_client
from src.infrastructure.models import (
    ActiveLearningRecord,
    CandidateEmbedding,
    ClassifierEvaluationComparison,
    ModelArtifact,
    ModelClass,
    ModelEvaluationMetric,
    ModelVersion,
    SupportShot,
    TextEmbedding,
)

config_manager = ConfigManager()


def _resolve_unique_classifier_version_tag(session: Session, requested_tag: str) -> str:
    """Returns a unique classifier version_tag, auto-incrementing minor version on collision."""
    existing_tags = {
        row[0]
        for row in session.execute(
            select(ModelVersion.version_tag).where(ModelVersion.model_type == "CLASSIFIER")
        ).all()
    }
    if requested_tag not in existing_tags:
        return requested_tag

    tag_pattern = re.compile(r"^(.*-v)(\d+)\.(\d+)$")
    match = tag_pattern.match(requested_tag)
    if match:
        prefix, major, max_minor = match.group(1), match.group(2), int(match.group(3))
        for tag in existing_tags:
            tag_match = tag_pattern.match(tag)
            if tag_match and tag_match.group(1) == prefix and tag_match.group(2) == major:
                max_minor = max(max_minor, int(tag_match.group(3)))
        next_minor = max_minor + 1
        while f"{prefix}{major}.{next_minor}" in existing_tags:
            next_minor += 1
        return f"{prefix}{major}.{next_minor}"

    suffix = 2
    while f"{requested_tag}-{suffix}" in existing_tags:
        suffix += 1
    return f"{requested_tag}-{suffix}"


def compute_sharpness(img_bgr: np.ndarray) -> float:
    """Computes Laplacian variance sharpness of a BGR image."""
    if img_bgr is None or img_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def canonicalize_shot_key(s3_key: Optional[str]) -> str:
    """Returns a bucket-qualified canonical S3 key for deduplication across classes."""
    clean = (s3_key or "").strip().lstrip("/")
    if not clean:
        return ""
    bucket, obj_key = minio_client.resolve_s3_location(clean)
    return f"{bucket}/{obj_key}"


def classify_shot_source(s3_key: Optional[str]) -> str:
    """Classifies whether a support shot originated from verified candidates or baseline."""
    clean = (s3_key or "").strip().lstrip("/")
    if not clean:
        return "baseline"
    _, obj_key = minio_client.resolve_s3_location(clean)
    return "verified_candidate" if obj_key.startswith("candidates/") else "baseline"


class FewShotSupportManager:
    """
    Manages Configurable Few-Shot Support Pools and TIMO Collapsed Classifier calculation
    according to the Diversity K-Means & Anchor Replacement Policy.
    All parameters (total_shots, num_anchors, alpha, etc.) are fully configurable.
    """

    def __init__(self, config: Optional[ConfigManager] = None) -> None:
        self.config = config or config_manager

    def get_support_config(self) -> Dict[str, Any]:
        cfg = self.config.get("few_shot_support", {})
        return {
            "min_shots_per_class": int(cfg.get("min_shots_per_class", 8)),
            "shots_per_class": int(cfg.get("shots_per_class", 16)),
            "num_anchors": int(cfg.get("num_anchors", 4)),
            "num_medoids": int(cfg.get("num_medoids", 12)),
            "min_crop_size": int(cfg.get("min_crop_size", 20)),
            "min_sharpness": float(cfg.get("min_sharpness", 15.0)),
        }

    def get_timo_config(self) -> Dict[str, Any]:
        cfg = self.config.get("timo", {})
        return {
            "alpha": float(cfg.get("alpha", 250.0)),
            "beta": float(cfg.get("beta", 0.8)),
            "prompt_template": str(self.config.classifier_prompt_template),
        }

    def select_support_shots(
        self,
        candidates: List[Dict[str, Any]],
        visual_features: Optional[np.ndarray] = None,
        total_shots: Optional[int] = None,
        num_anchors: Optional[int] = None,
        random_state: int = 42,
    ) -> List[Dict[str, Any]]:
        cfg = self.get_support_config()
        total_budget = int(total_shots) if total_shots is not None else cfg["shots_per_class"]
        n_anchors = int(num_anchors) if num_anchors is not None else cfg["num_anchors"]
        preserve_pinned = True

        n_samples = len(candidates)
        if n_samples == 0:
            return []

        # If total pool is within budget, keep all
        if n_samples <= total_budget:
            selected = []
            for idx, c in enumerate(candidates):
                item = dict(c)
                if "role" not in item or not item["role"]:
                    item["role"] = "ANCHOR" if idx < n_anchors else "MEDOID"
                selected.append(item)
            return selected

        # 1. Partition into Pinned vs Unpinned
        pinned_items: List[Tuple[int, Dict[str, Any]]] = []
        unpinned_items: List[Tuple[int, Dict[str, Any]]] = []

        for idx, c in enumerate(candidates):
            if preserve_pinned and c.get("is_pinned", False):
                pinned_items.append((idx, c))
            else:
                unpinned_items.append((idx, c))

        # If pinned items alone exceed budget, take all pinned
        if len(pinned_items) >= total_budget:
            logger.warning(f"Pinned items ({len(pinned_items)}) >= budget ({total_budget}). Returning pinned items.")
            return [dict(c) for _, c in pinned_items[:total_budget]]

        available_budget = total_budget - len(pinned_items)
        selected_indices = set([idx for idx, _ in pinned_items])
        final_results = [dict(c) for _, c in pinned_items]

        # 2. Select Anchors from unpinned candidates (Area x Sharpness)
        target_anchors = max(0, min(n_anchors - len([c for _, c in pinned_items if c.get("role") == "ANCHOR"]), available_budget))
        
        # Scoring function: Area x Sharpness
        def _clarity_score(item: Dict[str, Any]) -> float:
            w = float(item.get("width", 32))
            h = float(item.get("height", 32))
            sh = float(item.get("sharpness", 1.0))
            return (w * h) * max(sh, 1.0)

        unpinned_sorted = sorted(unpinned_items, key=lambda x: _clarity_score(x[1]), reverse=True)
        chosen_anchor_tuples = unpinned_sorted[:target_anchors]

        for idx, c in chosen_anchor_tuples:
            item = dict(c)
            item["role"] = "ANCHOR"
            final_results.append(item)
            selected_indices.add(idx)

        remaining_budget = total_budget - len(final_results)
        if remaining_budget <= 0:
            return final_results

        # 3. Select Diverse Medoids from remaining unpinned items
        remaining_unpinned = [t for t in unpinned_sorted if t[0] not in selected_indices]
        if not remaining_unpinned:
            return final_results

        if len(remaining_unpinned) <= remaining_budget or visual_features is None:
            # Fallback to top remaining by score
            for idx, c in remaining_unpinned[:remaining_budget]:
                item = dict(c)
                item["role"] = "MEDOID"
                final_results.append(item)
            return final_results

        # Extract embeddings for remaining candidates
        rem_indices = [t[0] for t in remaining_unpinned]
        rem_feats = visual_features[rem_indices]

        # Normalize features
        norm = np.linalg.norm(rem_feats, axis=1, keepdims=True)
        rem_feats_norm = rem_feats / np.clip(norm, 1e-8, None)

        # Run K-Means++ on visual embeddings with k = remaining_budget
        k = min(remaining_budget, len(remaining_unpinned))
        rng = np.random.RandomState(random_state)

        # K-Means++ initialization
        first_center_idx = rng.choice(len(rem_feats_norm))
        centers = [rem_feats_norm[first_center_idx].copy()]

        for _ in range(1, k):
            dists = cdist(rem_feats_norm, np.array(centers), metric="sqeuclidean")
            min_dists = np.min(dists, axis=1)
            total_d = np.sum(min_dists)
            probs = (min_dists / total_d) if total_d > 1e-12 else None
            next_idx = rng.choice(len(rem_feats_norm), p=probs)
            centers.append(rem_feats_norm[next_idx].copy())

        centers_arr = np.array(centers)

        # 10 Lloyd iterations for centroid refinement
        for _ in range(10):
            dists = cdist(rem_feats_norm, centers_arr, metric="sqeuclidean")
            labels = np.argmin(dists, axis=1)
            new_centers = np.empty_like(centers_arr)
            for m in range(k):
                mask = (labels == m)
                if np.any(mask):
                    new_centers[m] = np.mean(rem_feats_norm[mask], axis=0)
                else:
                    new_centers[m] = centers_arr[m]
            centers_arr = new_centers

        # Select medoids: the candidate closest to each centroid
        cluster_dists = cdist(rem_feats_norm, centers_arr, metric="sqeuclidean")
        chosen_local_medoids = []
        for m in range(k):
            medoid_local_idx = int(np.argmin(cluster_dists[:, m]))
            if medoid_local_idx not in chosen_local_medoids:
                chosen_local_medoids.append(medoid_local_idx)

        # If any collisions, backfill
        if len(chosen_local_medoids) < remaining_budget:
            for l_idx in range(len(rem_feats_norm)):
                if l_idx not in chosen_local_medoids:
                    chosen_local_medoids.append(l_idx)
                if len(chosen_local_medoids) >= remaining_budget:
                    break

        for l_idx in chosen_local_medoids[:remaining_budget]:
            orig_idx, c = remaining_unpinned[l_idx]
            item = dict(c)
            item["role"] = "MEDOID"
            final_results.append(item)

        logger.info(
            f"Selected {len(final_results)} support shots "
            f"({len([x for x in final_results if x.get('role') == 'ANCHOR'])} Anchors, "
            f"{len([x for x in final_results if x.get('role') == 'MEDOID'])} Medoids, "
            f"{len(pinned_items)} Pinned)."
        )
        return final_results

    def compute_timo_classifier(
        self,
        support_features: torch.Tensor,
        support_labels: torch.Tensor,
        text_features: torch.Tensor,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.get_timo_config()
        a = cfg["alpha"] if alpha is None else float(alpha)
        b = cfg["beta"] if beta is None else float(beta)

        if device is None:
            device = support_features.device if isinstance(support_features, torch.Tensor) else torch.device("cpu")

        if not isinstance(support_features, torch.Tensor):
            support_features = torch.tensor(support_features, dtype=torch.float32, device=device)
        else:
            support_features = support_features.to(device=device, dtype=torch.float32)

        if not isinstance(support_labels, torch.Tensor):
            support_labels = torch.tensor(support_labels, dtype=torch.long, device=device)
        else:
            support_labels = support_labels.to(device=device, dtype=torch.long)

        if not isinstance(text_features, torch.Tensor):
            text_features = torch.tensor(text_features, dtype=torch.float32, device=device)
        else:
            text_features = text_features.to(device=device, dtype=torch.float32)

        num_classes = text_features.shape[0]
        dim = text_features.shape[1]

        vecs_v = support_features / torch.clamp(support_features.norm(dim=-1, keepdim=True), min=1e-8)
        t_proto = text_features / torch.clamp(text_features.norm(dim=-1, keepdim=True), min=1e-8)
        clip_weights = t_proto.t()

        labels_t = torch.arange(num_classes, device=device, dtype=torch.long)
        vecs_c = torch.cat([vecs_v, b * t_proto], dim=0)
        labels_c = torch.cat([support_labels, labels_t], dim=0)

        mus_list = []
        for i in range(num_classes):
            mask = labels_c == i
            if mask.any():
                mus_list.append(vecs_c[mask].mean(dim=0))
            else:
                mus_list.append(t_proto[i])
        mus = torch.stack(mus_list, dim=0)
        mus = mus / torch.clamp(mus.norm(dim=-1, keepdim=True), min=1e-8)

        center_vecs = torch.cat([vecs_c[labels_c == i] - mus[i].unsqueeze(0) for i in range(num_classes)], dim=0)
        cov = center_vecs.T.cov()
        reg = cov.trace() * torch.eye(dim, device=device, dtype=cov.dtype)
        mat_reg = (center_vecs.shape[0] - 1) * cov + reg
        try:
            cov_inv = dim * torch.linalg.pinv(mat_reg)
        except Exception:
            cov_inv = dim * torch.linalg.pinv(mat_reg.cpu()).to(device=device, dtype=cov.dtype)

        ps = torch.ones(num_classes, device=device, dtype=torch.float32) / float(num_classes)
        w_gda = mus @ cov_inv
        b_gda = ps.log() - 0.5 * torch.einsum("nd, dc, nc -> n", mus, cov_inv, mus)

        w_timo = a * clip_weights + w_gda.t()
        b_timo = b_gda

        del center_vecs, cov, reg, cov_inv, w_gda, vecs_c, labels_c
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return w_timo, b_timo

    def _resolve_active_classifier_id(self, session: Session, fallback: int = 2) -> int:
        active = (
            session.query(ModelVersion.id)
            .filter(ModelVersion.model_type == "CLASSIFIER", ModelVersion.is_active == True)
            .order_by(ModelVersion.id.desc())
            .first()
        )
        return int(active[0]) if active else fallback

    def get_support_shots_metadata(self, model_id: Optional[int] = None) -> Dict[str, Any]:
        try:
            with Session(sync_engine) as session:
                target_model_id = model_id if model_id is not None else self._resolve_active_classifier_id(session)
                res = session.query(
                    func.count(SupportShot.id),
                    func.coalesce(func.max(SupportShot.id), 0),
                ).filter(SupportShot.model_id == target_model_id).first()
                count, max_id = (res[0], res[1]) if res else (0, 0)
                return {"sample_count": int(count), "max_id": int(max_id), "model_id": target_model_id}
        except Exception as e:
            logger.warning(f"Could not load support shots metadata: {e}")
            return {"sample_count": 0, "max_id": 0, "model_id": model_id if model_id is not None else 0}

    def build_and_save_timo_classifier(
        self,
        support_cache_file: Optional[str] = None,
        text_embeddings_file: Optional[str] = None,
        output_path: Optional[str] = None,
        device: Optional[str] = None,
        model_id: Optional[int] = None,
    ) -> Path:
        base_dir = Path(__file__).resolve().parent.parent.parent
        dev = torch.device(device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu"))
        out_path = Path(output_path) if output_path else (base_dir / "working" / "embeddings" / "timo.pt")

        keys, labels, text_emb = None, None, None
        resolved_model_id = model_id

        try:
            with Session(sync_engine) as session:
                if resolved_model_id is None:
                    resolved_model_id = self._resolve_active_classifier_id(session)
                stmt_supp = (
                    select(ModelClass.class_index, SupportShot.embedding)
                    .join(ModelClass, SupportShot.class_id == ModelClass.id)
                    .where(SupportShot.model_id == resolved_model_id)
                    .order_by(ModelClass.class_index, SupportShot.id)
                )
                supp_rows = session.execute(stmt_supp).fetchall()
                if supp_rows:
                    c_indices = [r[0] for r in supp_rows]
                    embs = [np.array(r[1], dtype=np.float32) for r in supp_rows]
                    keys = torch.tensor(np.array(embs), device=dev)
                    labels = torch.tensor(c_indices, dtype=torch.long, device=dev)

                    supp_cache_path = base_dir / "working" / "embeddings" / "support_cache_mobileclip_s2.pt"
                    supp_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        torch.save({
                            "keys": keys.cpu(),
                            "labels": labels.cpu(),
                            "meta": {
                                "model_id": resolved_model_id,
                                "sample_count": int(keys.shape[0]),
                            }
                        }, supp_cache_path)
                    except Exception as e:
                        logger.warning(f"Failed to persist support cache snapshot: {e}")

                stmt_text = (
                    select(ModelClass.class_index, TextEmbedding.embedding)
                    .join(ModelClass, TextEmbedding.class_id == ModelClass.id)
                    .where(TextEmbedding.model_id == resolved_model_id)
                    .order_by(ModelClass.class_index)
                )
                text_rows = session.execute(stmt_text).fetchall()
                if text_rows:
                    text_embs = [np.array(r[1], dtype=np.float32) for r in text_rows]
                    text_emb = torch.tensor(np.array(text_embs), device=dev)
        except Exception as e:
            logger.warning(f"Could not load vectors from database: {e}")

        if keys is None or text_emb is None:
            if support_cache_file:
                supp_path = Path(support_cache_file)
            else:
                working_supp = base_dir / "working" / "embeddings" / "support_cache_mobileclip_s2.pt"
                eval_supp = base_dir / "outputs" / "evaluation" / "tip_cache.pt"
                supp_path = working_supp if working_supp.exists() else eval_supp

            if text_embeddings_file:
                text_path = Path(text_embeddings_file)
            else:
                working_text = base_dir / "working" / "embeddings" / "text_embeddings_mobileclip_s2.pt"
                weights_text = base_dir / "weights" / "embeddings" / "text_embeddings_mobileclip_s2.pt"
                text_path = working_text if working_text.exists() else weights_text

            if not supp_path.exists():
                raise FileNotFoundError(f"Support cache file not found at: {supp_path}")
            if not text_path.exists():
                raise FileNotFoundError(f"Text embeddings file not found at: {text_path}")
            logger.info(f"Loading support features from {supp_path} and text embeddings from {text_path}")
            supp_data = torch.load(supp_path, map_location=dev)
            text_emb = torch.load(text_path, map_location=dev)
            keys = supp_data["keys"] if isinstance(supp_data, dict) else supp_data
            labels = supp_data["labels"] if isinstance(supp_data, dict) else torch.zeros(len(keys), dtype=torch.long)

        w_timo, b_timo = self.compute_timo_classifier(
            support_features=keys,
            support_labels=labels,
            text_features=text_emb,
            device=dev,
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta_info = self.get_support_shots_metadata(model_id=resolved_model_id)
        meta_info["num_classes"] = int(w_timo.shape[1])
        torch.save({"weights": w_timo.cpu(), "bias": b_timo.cpu(), "meta": meta_info}, out_path)
        logger.info(f"TIMO Collapsed Classifier weights saved to {out_path} (weights shape: {list(w_timo.shape)}, bias shape: {list(b_timo.shape)})")
        return out_path

    def build_timo_classifier(
        self,
        model_id: Optional[int] = None,
        save_cache: bool = True,
        device: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out_path = self.build_and_save_timo_classifier(
            device=device,
            model_id=model_id,
        )
        ckpt = torch.load(out_path, map_location=device if device is not None else "cpu")
        return ckpt["weights"], ckpt["bias"]

    @staticmethod
    def _load_catalog_metadata_map(
        base_dir: Path,
        verified_map: Dict[str, Any],
        catalog_shots_by_code: Optional[Dict[str, List[Dict[str, Any]]]],
    ) -> Dict[str, Dict[str, Any]]:
        meta_by_code: Dict[str, Dict[str, Any]] = {}
        cat_file = base_dir / "configs" / "vietnam_traffic_sign_catalog.json"
        if cat_file.exists():
            try:
                with open(cat_file, "r", encoding="utf-8") as f:
                    for item in json.load(f):
                        sc = item.get("signCode")
                        if not sc:
                            continue
                        cat_obj = item.get("category")
                        cat_code = cat_obj.get("code") if isinstance(cat_obj, dict) else None
                        meta_by_code[sc] = {
                            "sign_code": sc,
                            "name_en": item.get("nameEn"),
                            "name_vi": item.get("nameVi"),
                            "category": cat_code,
                        }
            except Exception as e:
                logger.warning(f"Failed to read catalog file {cat_file}: {e}")

        if catalog_shots_by_code:
            for sc, shot_list in catalog_shots_by_code.items():
                if not sc or not shot_list:
                    continue
                first = shot_list[0]
                existing = meta_by_code.get(sc, {})
                meta_by_code[sc] = {
                    "sign_code": sc,
                    "name_en": first.get("name_en") or existing.get("name_en"),
                    "name_vi": first.get("name_vi") or existing.get("name_vi"),
                    "category": existing.get("category"),
                }

        for item in verified_map.values():
            sc = item.get("sign_code")
            if not sc:
                continue
            existing = meta_by_code.get(sc, {})
            meta_by_code[sc] = {
                "sign_code": sc,
                "name_en": item.get("name_en") or existing.get("name_en"),
                "name_vi": item.get("name_vi") or existing.get("name_vi"),
                "category": item.get("category") or existing.get("category"),
            }

        cache_file = base_dir / "working" / "data" / "catalog_metadata_cache.json"
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_file = cache_file.with_suffix(".json.tmp")
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(meta_by_code, f, ensure_ascii=False, indent=2)
            tmp_file.replace(cache_file)
        except Exception as e:
            logger.warning(f"Failed to persist catalog metadata cache: {e}")

        return meta_by_code

    @staticmethod
    def _resolve_unique_class_name(
        sign_code: str,
        meta_by_code: Dict[str, Dict[str, Any]],
        used_names: set,
        class_index: int,
    ) -> str:
        meta = meta_by_code.get(sign_code, {})
        raw_name = str(meta.get("name_en") or sign_code).strip()
        candidate = raw_name[:100]
        if candidate and candidate not in used_names:
            used_names.add(candidate)
            return candidate
        suffix = f" ({sign_code})"
        base = raw_name[: max(1, 100 - len(suffix))].strip()
        alt = f"{base}{suffix}"[:100]
        if alt not in used_names:
            used_names.add(alt)
            return alt
        fallback = f"{sign_code}_{class_index}"[:100]
        used_names.add(fallback)
        return fallback

    def rebuild_classifier_from_verified_candidates(
        self,
        version_tag: str,
        note: Optional[str] = None,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        min_shots_per_class: Optional[int] = None,
        shots_per_class: Optional[int] = None,
        num_anchors: Optional[int] = None,
        num_medoids: Optional[int] = None,
        min_sharpness: Optional[float] = None,
        force: bool = False,
        sample_limit: Optional[int] = None,
        base_model_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        t0_prep = time.perf_counter()
        support_cfg = self.get_support_config()
        target_shots = int(shots_per_class if shots_per_class is not None else support_cfg["shots_per_class"])
        min_shots = int(min_shots_per_class if min_shots_per_class is not None else support_cfg["min_shots_per_class"])
        if min_shots < 1:
            raise ValueError(f"min_shots_per_class ({min_shots}) must be >= 1.")
        if min_shots > target_shots:
            raise ValueError(f"min_shots_per_class ({min_shots}) cannot exceed shots_per_class ({target_shots}).")
        base_dir = Path(__file__).resolve().parent.parent.parent
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        sync_verified_candidates_from_backend()
        catalog_shots_by_code = fetch_catalog_support_shots_from_backend()

        cache_map_file = base_dir / "working" / "data" / "verified_signs_cache.json"
        verified_map: Dict[str, Any] = {}
        if cache_map_file.exists():
            with open(cache_map_file, "r", encoding="utf-8") as f:
                verified_map = json.load(f)

        meta_by_code = self._load_catalog_metadata_map(base_dir, verified_map, catalog_shots_by_code)

        with Session(sync_engine) as session:
            resolved_tag = _resolve_unique_classifier_version_tag(session, version_tag)
            if resolved_tag != version_tag:
                logger.warning(f"Requested version_tag '{version_tag}' already exists; auto-incremented to '{resolved_tag}'")
                version_tag = resolved_tag

            active_ver = (
                session.query(ModelVersion)
                .filter(ModelVersion.model_type == "CLASSIFIER", ModelVersion.is_active == True)
                .order_by(ModelVersion.id.desc())
                .first()
            )
            if not active_ver:
                active_ver = (
                    session.query(ModelVersion)
                    .filter(ModelVersion.model_type == "CLASSIFIER")
                    .order_by(ModelVersion.id.desc())
                    .first()
                )
            active_ref_id = active_ver.id if active_ver else None
            ref_model_id = base_model_id if base_model_id is not None else active_ref_id
            if ref_model_id is None:
                raise RuntimeError("No baseline classifier version found in database.")

            class_stmt = (
                select(ModelClass.id, ModelClass.class_index, ModelClass.sign_code, ModelClass.class_name)
                .where(ModelClass.model_id == ref_model_id)
                .order_by(ModelClass.class_index.asc())
            )
            class_rows = list(session.execute(class_stmt).fetchall())
            sign_code_to_class = {r[2]: (r[0], r[1]) for r in class_rows if r[2]}
            class_index_to_id: Dict[int, Optional[int]] = {r[1]: r[0] for r in class_rows}
            used_class_names = {r[3] for r in class_rows if r[3]}

            cand_stmt = (
                select(CandidateEmbedding.candidate_id, CandidateEmbedding.embedding, CandidateEmbedding.s3_key)
                .order_by(CandidateEmbedding.created_at.asc())
            )
            cand_rows = session.execute(cand_stmt).fetchall()

            supp_stmt = (
                select(ModelClass.class_index, SupportShot.role, SupportShot.embedding, SupportShot.s3_key)
                .join(ModelClass, SupportShot.class_id == ModelClass.id)
                .where(SupportShot.model_id == ref_model_id)
                .order_by(ModelClass.class_index, SupportShot.id)
            )
            supp_rows = session.execute(supp_stmt).fetchall()

            text_stmt = (
                select(ModelClass.class_index, TextEmbedding.embedding)
                .join(ModelClass, TextEmbedding.class_id == ModelClass.id)
                .where(TextEmbedding.model_id == ref_model_id)
                .order_by(ModelClass.class_index)
            )
            text_rows = session.execute(text_stmt).fetchall()

        verified_cand_pool = []
        for r in cand_rows:
            cid_str = str(r[0])
            if cid_str in verified_map:
                sc = verified_map[cid_str].get("sign_code")
                if sc:
                    if not r[2]:
                        raise ValueError(f"Missing s3_key for verified candidate {cid_str}")
                    verified_cand_pool.append({
                        "candidate_id": cid_str,
                        "sign_code": sc,
                        "embedding": np.array(r[1], dtype=np.float32),
                        "s3_key": r[2],
                    })

        if sample_limit is not None and sample_limit > 0:
            verified_cand_pool = verified_cand_pool[:sample_limit]

        baseline_anchors: Dict[int, List[Tuple[np.ndarray, str]]] = {r[1]: [] for r in class_rows}
        baseline_medoids: Dict[int, List[Tuple[np.ndarray, str]]] = {r[1]: [] for r in class_rows}
        known_embs_by_s3_key: Dict[str, np.ndarray] = {}
        for c_idx, role, emb, shot_s3_key in supp_rows:
            if not shot_s3_key:
                raise ValueError(f"Missing s3_key for baseline support shot in class_index={c_idx}")
            arr = np.array(emb, dtype=np.float32)
            norm_key = shot_s3_key.lstrip("/")
            canon_key = canonicalize_shot_key(norm_key)
            known_embs_by_s3_key[norm_key] = arr
            known_embs_by_s3_key[canon_key] = arr
            known_embs_by_s3_key[f"{settings.MINIO_CATALOG_BUCKET}/{norm_key}"] = arr
            if role == "ANCHOR":
                baseline_anchors[c_idx].append((arr, shot_s3_key))
            else:
                baseline_medoids[c_idx].append((arr, shot_s3_key))

        for item in verified_cand_pool:
            norm_key = item["s3_key"].lstrip("/")
            canon_key = canonicalize_shot_key(norm_key)
            known_embs_by_s3_key[norm_key] = item["embedding"]
            known_embs_by_s3_key[canon_key] = item["embedding"]
            known_embs_by_s3_key[f"{settings.MINIO_OUTPUT_BUCKET}/{norm_key}"] = item["embedding"]

        catalog_resolved_by_code: Dict[str, Tuple[List[Tuple[np.ndarray, str]], List[Tuple[np.ndarray, str]]]] = {}
        pinned_canon_keys: set[str] = set()
        if catalog_shots_by_code:
            existing_catalog_keys = minio_client.list_bucket_keys(settings.MINIO_CATALOG_BUCKET)
            failed_s3_keys = set()
            for sc, cat_shots in catalog_shots_by_code.items():
                if not cat_shots:
                    continue
                cat_anchors: List[Tuple[np.ndarray, str]] = []
                cat_medoids: List[Tuple[np.ndarray, str]] = []
                seen_keys = set()
                for cs in cat_shots:
                    sk = cs["s3_key"].lstrip("/")
                    canon_sk = canonicalize_shot_key(sk)
                    if canon_sk in seen_keys or canon_sk in failed_s3_keys:
                        continue
                    seen_keys.add(canon_sk)
                    emb_arr = known_embs_by_s3_key.get(canon_sk)
                    if emb_arr is None:
                        emb_arr = known_embs_by_s3_key.get(sk)
                    if emb_arr is None:
                        if existing_catalog_keys is not None:
                            bucket, obj_key = minio_client.resolve_s3_location(sk)
                            if bucket == settings.MINIO_CATALOG_BUCKET and obj_key not in existing_catalog_keys:
                                failed_s3_keys.add(canon_sk)
                                continue
                        emb_arr = compute_embedding_from_s3_key(sk)
                        if emb_arr is not None:
                            known_embs_by_s3_key[sk] = emb_arr
                            known_embs_by_s3_key[canon_sk] = emb_arr
                        else:
                            failed_s3_keys.add(canon_sk)
                    if emb_arr is None:
                        continue
                    if cs.get("is_pinned") and canon_sk:
                        pinned_canon_keys.add(canon_sk)
                    if cs["role"] == "ANCHOR":
                        cat_anchors.append((emb_arr, sk))
                    else:
                        cat_medoids.append((emb_arr, sk))
                if cat_anchors or cat_medoids:
                    catalog_resolved_by_code[sc] = (cat_anchors, cat_medoids)

        candidate_new_codes = {item["sign_code"] for item in verified_cand_pool if item["sign_code"] not in sign_code_to_class}
        candidate_new_codes.update(sc for sc in catalog_resolved_by_code.keys() if sc not in sign_code_to_class)
        new_codes_set = set()
        skipped_new_codes: Dict[str, int] = {}
        for sc in sorted(candidate_new_codes):
            unique_keys = set()
            cat_anchors, cat_medoids = catalog_resolved_by_code.get(sc, ([], []))
            for _, sk in cat_anchors + cat_medoids:
                unique_keys.add(canonicalize_shot_key(sk) or sk)
            for item in verified_cand_pool:
                if item["sign_code"] == sc:
                    sk = item["s3_key"]
                    unique_keys.add(canonicalize_shot_key(sk) or sk)
            shot_count = len(unique_keys)
            if not force and shot_count < min_shots:
                skipped_new_codes[sc] = shot_count
                continue
            new_codes_set.add(sc)

        if skipped_new_codes:
            logger.warning(f"Skipping {len(skipped_new_codes)} new class(es) below min_shots_per_class={min_shots}: {skipped_new_codes}")

        new_class_indices = set()
        next_class_idx = (max(class_index_to_id.keys()) + 1) if class_index_to_id else 0

        for sc in sorted(new_codes_set):
            new_cname = self._resolve_unique_class_name(sc, meta_by_code, used_class_names, next_class_idx)
            class_rows.append((None, next_class_idx, sc, new_cname))
            sign_code_to_class[sc] = (None, next_class_idx)
            class_index_to_id[next_class_idx] = None
            baseline_anchors[next_class_idx] = []
            baseline_medoids[next_class_idx] = []
            new_class_indices.add(next_class_idx)
            next_class_idx += 1

        if new_class_indices:
            logger.info(f"Registering {len(new_class_indices)} new traffic sign class(es) into classifier rebuild: {sorted(new_codes_set)}")

        idx_to_sign_code: Dict[int, str] = {r[1]: r[2] for r in class_rows if r[2]}
        authoritative_code_by_key: Dict[str, str] = {}
        for sc, (cat_anchors, cat_medoids) in catalog_resolved_by_code.items():
            for _, sk in cat_anchors + cat_medoids:
                ck = canonicalize_shot_key(sk)
                if ck:
                    authoritative_code_by_key[ck] = sc
        for item in verified_cand_pool:
            ck = canonicalize_shot_key(item["s3_key"])
            if ck:
                authoritative_code_by_key[ck] = item["sign_code"]

        removed_from_class: Dict[int, bool] = {}
        for c_idx, c_code in idx_to_sign_code.items():
            kept_anchors = []
            for emb_arr, sk in baseline_anchors.get(c_idx, []):
                ck = canonicalize_shot_key(sk)
                owner = authoritative_code_by_key.get(ck)
                if owner is not None and owner != c_code:
                    removed_from_class[c_idx] = True
                    continue
                kept_anchors.append((emb_arr, sk))
            baseline_anchors[c_idx] = kept_anchors

            kept_medoids = []
            for emb_arr, sk in baseline_medoids.get(c_idx, []):
                ck = canonicalize_shot_key(sk)
                owner = authoritative_code_by_key.get(ck)
                if owner is not None and owner != c_code:
                    removed_from_class[c_idx] = True
                    continue
                kept_medoids.append((emb_arr, sk))
            baseline_medoids[c_idx] = kept_medoids

        if removed_from_class:
            logger.info(f"Pruned reassigned cross-class shots from {len(removed_from_class)} baseline class(es)")

        for sc, (cat_anchors, cat_medoids) in catalog_resolved_by_code.items():
            if sc not in sign_code_to_class:
                continue
            _, c_idx = sign_code_to_class[sc]
            if cat_anchors:
                valid_anchors = [
                    (emb_arr, sk)
                    for emb_arr, sk in cat_anchors
                    if authoritative_code_by_key.get(canonicalize_shot_key(sk), sc) == sc
                ]
                pinned_a = [x for x in valid_anchors if canonicalize_shot_key(x[1]) in pinned_canon_keys]
                unpinned_a = [x for x in valid_anchors if canonicalize_shot_key(x[1]) not in pinned_canon_keys]
                baseline_anchors[c_idx] = pinned_a + unpinned_a
            if cat_medoids:
                existing_medoids = list(baseline_medoids.get(c_idx, []))
                existing_keys = {canonicalize_shot_key(sk) for _, sk in existing_medoids}
                for emb_arr, sk in cat_medoids:
                    ck = canonicalize_shot_key(sk)
                    if ck and ck not in existing_keys and authoritative_code_by_key.get(ck, sc) == sc:
                        existing_keys.add(ck)
                        existing_medoids.append((emb_arr, sk))
                pinned_m = [x for x in existing_medoids if canonicalize_shot_key(x[1]) in pinned_canon_keys]
                unpinned_m = [x for x in existing_medoids if canonicalize_shot_key(x[1]) not in pinned_canon_keys]
                baseline_medoids[c_idx] = pinned_m + unpinned_m

        matched_candidates = []
        for item in verified_cand_pool:
            sc = item["sign_code"]
            if sc in sign_code_to_class:
                c_id, c_idx = sign_code_to_class[sc]
                matched_candidates.append({
                    "candidate_id": item["candidate_id"],
                    "class_id": c_id,
                    "class_index": c_idx,
                    "embedding": item["embedding"],
                    "s3_key": item["s3_key"],
                })

        cand_by_class: Dict[int, List[Tuple[np.ndarray, str]]] = {r[1]: [] for r in class_rows}
        for item in matched_candidates:
            cand_by_class[item["class_index"]].append((item["embedding"], item["s3_key"]))

        text_emb_by_idx: Dict[int, Any] = {r[0]: r[1] for r in text_rows}
        missing_text_rows = [(r[1], r[3]) for r in class_rows if r[1] not in text_emb_by_idx]
        if missing_text_rows:
            from src.core.model_manager import model_manager

            prompt_template = self.config.classifier_prompt_template or settings.CLASSIFIER_PROMPT_TEMPLATE
            missing_prompts = [
                prompt_template.format(str(cname).replace("_", " ").strip())
                for _, cname in missing_text_rows
            ]
            clf = model_manager.get_classifier()
            if clf is None:
                raise RuntimeError("Classifier model is not available to encode prompts for new classes.")
            new_text_feats = clf._encode_prompts(missing_prompts).detach().cpu().numpy().astype(np.float32)
            for i, (c_idx, _) in enumerate(missing_text_rows):
                text_emb_by_idx[c_idx] = new_text_feats[i].tolist()
            logger.info(f"Generated {len(missing_text_rows)} text embedding(s) using AI DB prompt template")

        ordered_text_rows = [(c_idx, text_emb_by_idx[c_idx]) for c_idx in sorted(class_index_to_id.keys())]

        affected_classes_count = sum(
            1 for c_idx in class_index_to_id
            if cand_by_class.get(c_idx) or c_idx in new_class_indices
        )
        prep_ms = round((time.perf_counter() - t0_prep) * 1000.0, 2)

        t0_build = time.perf_counter()
        target_anchors = num_anchors if num_anchors is not None else support_cfg["num_anchors"]
        target_medoids = (
            num_medoids
            if num_medoids is not None
            else (
                max(0, target_shots - target_anchors)
                if shots_per_class is not None or num_anchors is not None
                else support_cfg["num_medoids"]
            )
        )

        final_support_keys: List[np.ndarray] = []
        final_support_labels: List[int] = []
        final_shots_metadata: List[Tuple[int, str, str, List[float]]] = []
        global_seen_keys: set[str] = set()

        for c_idx in sorted(class_index_to_id.keys()):
            c_code = idx_to_sign_code.get(c_idx)
            anchors = baseline_anchors.get(c_idx, [])[:target_anchors]
            selected_anchors = 0
            for a_emb, a_s3_key in anchors:
                canon_a_key = canonicalize_shot_key(a_s3_key)
                if canon_a_key:
                    if canon_a_key in global_seen_keys:
                        continue
                    global_seen_keys.add(canon_a_key)
                final_support_keys.append(a_emb)
                final_support_labels.append(c_idx)
                final_shots_metadata.append((c_idx, "ANCHOR", a_s3_key, a_emb.tolist()))
                selected_anchors += 1

            cat_medoid_count = len(catalog_resolved_by_code.get(c_code, ([], []))[1]) if c_code else 0
            effective_target_medoids = min(
                max(0, target_shots - selected_anchors),
                max(target_medoids, cat_medoid_count),
            )

            medoid_pool: List[Tuple[np.ndarray, str]] = []
            seen_medoid_keys = set()
            for m_emb, m_s3_key in baseline_medoids.get(c_idx, []) + cand_by_class.get(c_idx, []):
                canon_m_key = canonicalize_shot_key(m_s3_key)
                if canon_m_key:
                    if canon_m_key in seen_medoid_keys or canon_m_key in global_seen_keys:
                        continue
                    owner = authoritative_code_by_key.get(canon_m_key)
                    if owner is not None and c_code is not None and owner != c_code:
                        continue
                    seen_medoid_keys.add(canon_m_key)
                medoid_pool.append((m_emb, m_s3_key))
            if not medoid_pool:
                continue

            pinned_medoids = [
                (m_emb, m_s3_key)
                for m_emb, m_s3_key in medoid_pool
                if canonicalize_shot_key(m_s3_key) in pinned_canon_keys
            ]
            unpinned_medoids = [
                (m_emb, m_s3_key)
                for m_emb, m_s3_key in medoid_pool
                if canonicalize_shot_key(m_s3_key) not in pinned_canon_keys
            ]
            locked_medoids = pinned_medoids[:effective_target_medoids]
            remaining_slots = effective_target_medoids - len(locked_medoids)

            needs_reselect = (
                c_idx in new_class_indices
                or bool(cand_by_class.get(c_idx))
                or bool(removed_from_class.get(c_idx))
                or len(baseline_medoids.get(c_idx, [])) < effective_target_medoids
            )
            if remaining_slots <= 0:
                chosen_medoids = locked_medoids
            elif not needs_reselect and len(unpinned_medoids) >= remaining_slots:
                chosen_medoids = locked_medoids + unpinned_medoids[:remaining_slots]
            elif len(unpinned_medoids) <= remaining_slots:
                chosen_medoids = locked_medoids + unpinned_medoids
            else:
                med_arr = np.array([m_emb for m_emb, _ in unpinned_medoids])
                norm = np.linalg.norm(med_arr, axis=1, keepdims=True)
                med_norm = med_arr / np.clip(norm, 1e-8, None)
                rng = np.random.RandomState(42)
                c0 = rng.choice(len(med_norm))
                centers = [med_norm[c0].copy()]
                for _ in range(1, remaining_slots):
                    dists = cdist(med_norm, np.array(centers), metric="sqeuclidean")
                    min_dists = np.min(dists, axis=1)
                    tot = np.sum(min_dists)
                    probs = (min_dists / tot) if tot > 1e-12 else None
                    next_idx = rng.choice(len(med_norm), p=probs)
                    centers.append(med_norm[next_idx].copy())
                dists_all = cdist(med_norm, np.array(centers), metric="sqeuclidean")
                chosen_indices = []
                for m in range(remaining_slots):
                    best_idx = int(np.argmin(dists_all[:, m]))
                    if best_idx not in chosen_indices:
                        chosen_indices.append(best_idx)
                for idx in range(len(med_norm)):
                    if len(chosen_indices) >= remaining_slots:
                        break
                    if idx not in chosen_indices:
                        chosen_indices.append(idx)
                chosen_medoids = locked_medoids + [unpinned_medoids[i] for i in chosen_indices[:remaining_slots]]

            for m_emb, m_s3_key in chosen_medoids:
                canon_m_key = canonicalize_shot_key(m_s3_key)
                if canon_m_key:
                    global_seen_keys.add(canon_m_key)
                final_support_keys.append(m_emb)
                final_support_labels.append(c_idx)
                final_shots_metadata.append((c_idx, "MEDOID", m_s3_key, m_emb.tolist()))

        keys_tensor = torch.tensor(np.array(final_support_keys), device=dev, dtype=torch.float32)
        labels_tensor = torch.tensor(final_support_labels, device=dev, dtype=torch.long)
        text_tensor = torch.tensor(np.array([np.asarray(r[1], dtype=np.float32) for r in ordered_text_rows]), device=dev, dtype=torch.float32)

        w_timo, b_timo = self.compute_timo_classifier(
            support_features=keys_tensor,
            support_labels=labels_tensor,
            text_features=text_tensor,
            alpha=alpha,
            beta=beta,
            device=dev,
        )
        build_ms = round((time.perf_counter() - t0_build) * 1000.0, 2)

        t0_save = time.perf_counter()
        now = datetime.now(timezone.utc)
        with Session(sync_engine) as session:
            new_version = ModelVersion(
                model_type="CLASSIFIER",
                version_tag=version_tag,
                is_active=False,
                note=note or f"Auto-rebuild with {len(matched_candidates)} verified samples",
                created_at=now,
            )
            session.add(new_version)
            session.flush()
            new_model_id = new_version.id

            new_class_map = {}
            for r in class_rows:
                mc = ModelClass(
                    model_id=new_model_id,
                    class_index=r[1],
                    class_name=r[3],
                    sign_code=r[2],
                    created_at=now,
                )
                session.add(mc)
                new_class_map[r[1]] = mc
            session.flush()

            for c_idx, emb_vec in ordered_text_rows:
                session.add(TextEmbedding(
                    model_id=new_model_id,
                    class_id=new_class_map[c_idx].id,
                    embedding=emb_vec,
                    created_at=now,
                ))
            for c_idx, role, s3_key, emb_list in final_shots_metadata:
                session.add(SupportShot(
                    model_id=new_model_id,
                    class_id=new_class_map[c_idx].id,
                    role=role,
                    s3_key=s3_key,
                    embedding=emb_list,
                    created_at=now,
                ))
            session.commit()

        out_dir = base_dir / "working" / "embeddings"
        out_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = out_dir / f"timo_{version_tag}.pt"
        meta_info = {
            "model_id": new_model_id,
            "version_tag": version_tag,
            "sample_count": len(final_support_labels),
            "num_classes": int(w_timo.shape[1]),
        }
        torch.save({"weights": w_timo.cpu(), "bias": b_timo.cpu(), "meta": meta_info}, artifact_path)
        logger.info(f"Saved rebuilt TIMO weights to {artifact_path}")
        artifact_size = artifact_path.stat().st_size if artifact_path.exists() else 0

        with Session(sync_engine) as session:
            session.add(ModelArtifact(
                model_id=new_model_id,
                artifact_type="TIMO",
                s3_key=f"models/classifiers/timo_{version_tag}.pt",
                artifact_url=str(artifact_path),
                file_size_bytes=artifact_size,
                created_at=now,
            ))
            session.commit()
        save_ms = round((time.perf_counter() - t0_save) * 1000.0, 2)

        t0_eval = time.perf_counter()
        eval_metrics = evaluator.evaluate_and_persist(
            model_id=new_model_id,
            weights=w_timo,
            bias=b_timo,
            split="TEST",
            note=note,
            class_code_to_index={code: idx for idx, code in idx_to_sign_code.items()},
        )
        eval_ms = round((time.perf_counter() - t0_eval) * 1000.0, 2)

        active_comp = None
        active_metrics_raw = evaluator.get_metrics_for_model(model_id=active_ref_id, split="test")
        active_metric_dict = {m["metric_name"]: m["metric_value"] for m in active_metrics_raw}
        if "top1_accuracy" in active_metric_dict and active_metric_dict["top1_accuracy"] is not None:
            delta_acc = eval_metrics["top1_accuracy"] - active_metric_dict["top1_accuracy"]
            delta_f1 = eval_metrics["macro_f1"] - (active_metric_dict.get("macro_f1") or 0.0)
            active_comp = {
                "active_version_id": active_ref_id,
                "delta_accuracy": f"{delta_acc:+.2f}%",
                "delta_f1": f"{delta_f1:+.4f}",
            }

        phases = [
            {
                "phase": "PREPARING_DATASET",
                "label": "Preparing Dataset",
                "status": "COMPLETED",
                "elapsed_ms": prep_ms,
                "items": [
                    {"key": "total_baseline_shots", "label": "Baseline Shots", "value": len(supp_rows), "unit": "shots"},
                    {"key": "new_verified_samples", "label": "New Verified Samples", "value": len(matched_candidates), "unit": "samples"},
                    {"key": "affected_classes_count", "label": "Affected Classes", "value": affected_classes_count, "unit": "classes"},
                ],
                "details": {
                    "total_baseline_shots": len(supp_rows),
                    "new_verified_samples": len(matched_candidates),
                    "affected_classes_count": affected_classes_count,
                },
            },
            {
                "phase": "BUILDING_MODEL",
                "label": "Building Classifier Weights",
                "status": "COMPLETED",
                "elapsed_ms": build_ms,
                "items": [
                    {"key": "strategy", "label": "Strategy", "value": "TIMO", "unit": None},
                    {"key": "updated_classes_count", "label": "Updated Classes", "value": affected_classes_count, "unit": "classes"},
                    {"key": "total_support_shots", "label": "Selected Support Shots", "value": len(final_support_labels), "unit": "shots"},
                ],
                "details": {
                    "strategy": "TIMO",
                    "updated_classes_count": affected_classes_count,
                    "total_support_shots": len(final_support_labels),
                },
            },
            {
                "phase": "SAVING_VERSION",
                "label": "Saving Version & Artifacts",
                "status": "COMPLETED",
                "elapsed_ms": save_ms,
                "items": [
                    {"key": "version_id", "label": "Version ID", "value": new_model_id, "unit": None},
                    {"key": "version_tag", "label": "Version Tag", "value": version_tag, "unit": None},
                    {"key": "artifact_size_bytes", "label": "Artifact Size", "value": round(artifact_size / 1024.0, 1), "unit": "KB"},
                ],
                "details": {
                    "version_id": new_model_id,
                    "version_tag": version_tag,
                    "artifact_size_bytes": artifact_size,
                },
            },
            {
                "phase": "EVALUATING",
                "label": "Evaluating on Test Set",
                "status": "COMPLETED",
                "elapsed_ms": eval_ms,
                "items": [
                    {"key": "split", "label": "Evaluation Split", "value": "TEST", "unit": None},
                    {"key": "sample_count", "label": "Test Samples", "value": 5911, "unit": "samples"},
                ],
                "details": {
                    "split": "TEST",
                    "sample_count": 5911,
                },
            },
        ]

        with Session(sync_engine) as session:
            session.query(ModelVersion).filter(ModelVersion.id == new_model_id).update({"phases": phases})
            session.commit()

        return {
            "status": "SUCCESS",
            "message": "Classifier rebuilt and evaluated successfully. Ready for deployment review.",
            "new_model": {
                "version_id": new_model_id,
                "version_tag": version_tag,
                "is_active": False,
                "artifact_path": str(artifact_path),
            },
            "evaluation_metrics": {
                "split": "TEST",
                "sample_count": 5911,
                "top1_accuracy": eval_metrics["top1_accuracy"],
                "top5_accuracy": eval_metrics["top5_accuracy"],
                "macro_f1": eval_metrics["macro_f1"],
                "latency_ms": eval_metrics["latency_ms"],
                "comparison_with_active": active_comp,
            },
            "phases": phases,
        }

    def resolve_classifier_version_pair(
        self,
        version_id: int,
        compare_to_id: Optional[int] = None,
    ) -> Tuple[Tuple[int, str], Tuple[int, str]]:
        with Session(sync_engine) as session:
            target = (
                session.query(ModelVersion)
                .filter(ModelVersion.id == version_id, ModelVersion.model_type == "CLASSIFIER")
                .first()
            )
            if not target:
                raise ValueError(f"Classifier version #{version_id} not found.")

            ref = None
            if compare_to_id is not None:
                ref = (
                    session.query(ModelVersion)
                    .filter(ModelVersion.id == compare_to_id, ModelVersion.model_type == "CLASSIFIER")
                    .first()
                )
                if not ref:
                    raise ValueError(f"Comparison classifier version #{compare_to_id} not found.")
            else:
                ref = (
                    session.query(ModelVersion)
                    .filter(
                        ModelVersion.model_type == "CLASSIFIER",
                        ModelVersion.is_active == True,
                        ModelVersion.id != version_id,
                    )
                    .first()
                )
                if not ref:
                    ref = (
                        session.query(ModelVersion)
                        .filter(ModelVersion.model_type == "CLASSIFIER", ModelVersion.id != version_id)
                        .order_by(ModelVersion.id.asc())
                        .first()
                    )
                if not ref:
                    ref = target

            return (target.id, target.version_tag), (ref.id, ref.version_tag)

    def load_timo_weights_for_version(self, version_id: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        base_dir = Path(__file__).resolve().parent.parent.parent
        with Session(sync_engine) as session:
            target = (
                session.query(ModelVersion)
                .filter(ModelVersion.id == version_id, ModelVersion.model_type == "CLASSIFIER")
                .first()
            )
            if not target:
                raise ValueError(f"Classifier version #{version_id} not found.")
            version_tag = target.version_tag
            artifact = (
                session.query(ModelArtifact)
                .filter(ModelArtifact.model_id == version_id, ModelArtifact.artifact_type == "TIMO")
                .first()
            )
            artifact_url = artifact.artifact_url if artifact else None
            artifact_s3_key = artifact.s3_key if artifact else None

        candidate_paths = []
        if artifact_url and not artifact_url.startswith(("http://", "https://")):
            candidate_paths.append(Path(artifact_url))
        candidate_paths.extend([
            base_dir / "working" / "embeddings" / f"timo_{version_tag}.pt",
            base_dir / "working" / "embeddings" / "timo.pt",
        ])
        artifact_file = next((p for p in candidate_paths if p.exists()), None)

        if artifact_file is None:
            s3_ref = artifact_s3_key or artifact_url
            if s3_ref:
                bucket, obj_key = minio_client.resolve_s3_location(s3_ref)
                cache_path = base_dir / "working" / "embeddings" / f"timo_{version_tag}.pt"
                if minio_client.download_file(bucket, obj_key, str(cache_path)):
                    artifact_file = cache_path

        if artifact_file is None or not artifact_file.exists():
            raise FileNotFoundError(f"TIMO weights for version #{version_id} ({version_tag}) not found.")

        ckpt = torch.load(artifact_file, map_location="cpu")
        return ckpt["weights"].float(), ckpt["bias"].float(), version_tag

    def get_support_diff(
        self,
        version_id: int,
        compare_to_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        (ver_id, ver_tag), (ref_id, ref_tag) = self.resolve_classifier_version_pair(version_id, compare_to_id)

        with Session(sync_engine) as session:
            class_rows = session.execute(
                select(ModelClass.class_index, ModelClass.sign_code, ModelClass.class_name)
                .where(ModelClass.model_id == ver_id)
                .order_by(ModelClass.class_index.asc())
            ).fetchall()

            def _load_shots(mid: int) -> Dict[int, List[Dict[str, Any]]]:
                rows = session.execute(
                    select(ModelClass.class_index, SupportShot.role, SupportShot.s3_key)
                    .join(ModelClass, SupportShot.class_id == ModelClass.id)
                    .where(SupportShot.model_id == mid)
                    .order_by(ModelClass.class_index.asc(), SupportShot.id.asc())
                ).fetchall()
                grouped: Dict[int, List[Dict[str, Any]]] = {}
                for c_idx, role, sk in rows:
                    grouped.setdefault(c_idx, []).append({
                        "role": role,
                        "s3_key": sk,
                        "image_url": minio_client.build_public_url(sk),
                        "source": classify_shot_source(sk),
                    })
                return grouped

            after_map = _load_shots(ver_id)
            before_map = _load_shots(ref_id)

        affected_classes = []
        for c_idx, sign_code, class_name in class_rows:
            before_shots = before_map.get(c_idx, [])
            after_shots = after_map.get(c_idx, [])
            before_keys = [s["s3_key"] for s in before_shots]
            after_keys = [s["s3_key"] for s in after_shots]
            new_verified_count = sum(1 for s in after_shots if s["source"] == "verified_candidate")
            if before_keys != after_keys or new_verified_count > 0:
                affected_classes.append({
                    "class_index": c_idx,
                    "sign_code": sign_code,
                    "class_name": class_name,
                    "new_verified_count": new_verified_count,
                    "before_shots": before_shots,
                    "after_shots": after_shots,
                })

        return {
            "version_id": ver_id,
            "version_tag": ver_tag,
            "compare_to_version_id": ref_id,
            "compare_to_version_tag": ref_tag,
            "affected_classes_count": len(affected_classes),
            "affected_classes": affected_classes,
        }

    def get_evaluation_comparison(
        self,
        version_id: int,
        compare_to_id: Optional[int] = None,
        split: str = "TEST",
    ) -> Dict[str, Any]:
        (ver_id, ver_tag), (ref_id, ref_tag) = self.resolve_classifier_version_pair(version_id, compare_to_id)
        split_upper = split.upper()

        with Session(sync_engine) as session:
            cached = session.execute(
                select(ClassifierEvaluationComparison).where(
                    ClassifierEvaluationComparison.version_id == ver_id,
                    ClassifierEvaluationComparison.compare_to_version_id == ref_id,
                    ClassifierEvaluationComparison.split == split_upper,
                )
            ).scalar_one_or_none()
            if cached is not None:
                logger.debug(
                    f"Loaded cached classifier comparison #{ver_id} vs #{ref_id} ({split_upper}) from PostgreSQL"
                )
                return {
                    "version_id": ver_id,
                    "version_tag": ver_tag,
                    "compare_to_version_id": ref_id,
                    "compare_to_version_tag": ref_tag,
                    "split": split_upper,
                    "sample_count": cached.sample_count,
                    "overall": cached.overall,
                    "overall_items": cached.overall_items,
                    "class_deltas": cached.class_deltas,
                    "confusion_diffs": cached.confusion_diffs,
                    "sample_diffs": cached.sample_diffs,
                    "summary": cached.summary,
                }

        w_after, b_after, _ = self.load_timo_weights_for_version(ver_id)
        w_before, b_before, _ = self.load_timo_weights_for_version(ref_id)

        with Session(sync_engine) as session:
            class_rows = session.execute(
                select(ModelClass.class_index, ModelClass.sign_code, ModelClass.class_name)
                .where(ModelClass.model_id == ver_id)
                .order_by(ModelClass.class_index.asc())
            ).fetchall()
        class_meta = {r[0]: (r[1], r[2]) for r in class_rows}

        comp = evaluator.compare_classifier_weights(
            weights_before=w_before,
            bias_before=b_before,
            weights_after=w_after,
            bias_after=b_after,
            class_meta=class_meta,
            split=split_upper,
        )
        comp["version_id"] = ver_id
        comp["version_tag"] = ver_tag
        comp["compare_to_version_id"] = ref_id
        comp["compare_to_version_tag"] = ref_tag
        comp["split"] = split_upper

        if comp.get("sample_count", 0) > 0:
            now = datetime.now(timezone.utc)
            with Session(sync_engine) as session:
                stmt = pg_insert(ClassifierEvaluationComparison).values(
                    version_id=ver_id,
                    compare_to_version_id=ref_id,
                    split=split_upper,
                    sample_count=comp["sample_count"],
                    overall=comp["overall"],
                    overall_items=comp.get("overall_items", []),
                    class_deltas=comp["class_deltas"],
                    confusion_diffs=comp["confusion_diffs"],
                    sample_diffs=comp["sample_diffs"],
                    summary=comp["summary"],
                    created_at=now,
                )
                stmt = stmt.on_conflict_do_update(
                    index_elements=["version_id", "compare_to_version_id", "split"],
                    set_={
                        "sample_count": stmt.excluded.sample_count,
                        "overall": stmt.excluded.overall,
                        "overall_items": stmt.excluded.overall_items,
                        "class_deltas": stmt.excluded.class_deltas,
                        "confusion_diffs": stmt.excluded.confusion_diffs,
                        "sample_diffs": stmt.excluded.sample_diffs,
                        "summary": stmt.excluded.summary,
                        "created_at": stmt.excluded.created_at,
                    },
                )
                session.execute(stmt)
                session.commit()
            logger.info(
                f"Saved classifier comparison #{ver_id} vs #{ref_id} ({split_upper}, {comp['sample_count']} samples) to PostgreSQL"
            )

        return comp

    def deploy_classifier_version(self, version_id: int) -> Dict[str, Any]:
        base_dir = Path(__file__).resolve().parent.parent.parent
        w, b, version_tag = self.load_timo_weights_for_version(version_id)

        with Session(sync_engine) as session:
            target = session.query(ModelVersion).filter(
                ModelVersion.id == version_id,
                ModelVersion.model_type == "CLASSIFIER",
            ).first()
            if not target:
                raise ValueError(f"Classifier version #{version_id} not found.")

            session.query(ModelVersion).filter(
                ModelVersion.model_type == "CLASSIFIER",
                ModelVersion.is_active == True,
            ).update({"is_active": False})
            target.is_active = True
            session.commit()

        class_manager.load_classes()
        from src.core.model_manager import model_manager
        cls_inst = model_manager.get_classifier()
        if cls_inst is not None:
            cls_inst.hot_reload_timo(w, b, model_id=version_id)

        anchors_path = base_dir / "working" / "embeddings" / f"visual_anchors_{version_id}.pt"
        anchors_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            torch.save({"anchors": w.cpu(), "bias": b.cpu(), "version_id": version_id}, anchors_path)
        except Exception as e:
            logger.warning(f"Could not persist visual anchors snapshot: {e}")

        batch_run_id = f"run_{version_tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        backend_sync = sync_classifier_support_shots_to_backend(version_id=version_id, replace_unpinned=True)
        logger.info(f"Classifier version #{version_id} ({version_tag}) successfully deployed to RAM and activated.")
        return {
            "status": "SUCCESS",
            "message": f"Model version #{version_id} successfully deployed and live in memory",
            "deployed_version_id": version_id,
            "version_tag": version_tag,
            "is_active": True,
            "deployed_at": datetime.now(timezone.utc).isoformat(),
            "batch_run_id": batch_run_id,
            "backend_sync": backend_sync,
        }

    def rollback_classifier_version(self) -> Dict[str, Any]:
        with Session(sync_engine) as session:
            active = session.query(ModelVersion).filter(
                ModelVersion.model_type == "CLASSIFIER",
                ModelVersion.is_active == True,
            ).first()
            active_id = active.id if active else 0

            prev = session.query(ModelVersion).filter(
                ModelVersion.model_type == "CLASSIFIER",
                ModelVersion.id != active_id,
            ).order_by(ModelVersion.id.desc()).first()

            if not prev:
                raise ValueError("No previous stable model version found to rollback.")

            prev_id = prev.id

        self.deploy_classifier_version(prev_id)
        logger.info(f"Classifier rolled back from #{active_id} to #{prev_id}")
        return {
            "status": "SUCCESS",
            "message": f"Successfully rolled back to previous stable model version #{prev_id}",
            "rolled_back_from": active_id,
            "active_version_id": prev_id,
            "version_tag": prev.version_tag,
        }

    def switch_classifier_version(self, version_id: int) -> Dict[str, Any]:
        res = self.deploy_classifier_version(version_id)
        return {
            "status": "SUCCESS",
            "message": f"Successfully switched active classifier to version #{version_id}",
            "switched_to_version_id": version_id,
            "version_tag": res["version_tag"],
            "is_active": True,
        }

    def deploy_detector_version(self, version_id: int) -> Dict[str, Any]:
        with Session(sync_engine) as session:
            target = session.query(ModelVersion).filter(
                ModelVersion.id == version_id,
                ModelVersion.model_type == "DETECTOR",
            ).first()
            if not target:
                raise ValueError(f"Detector version #{version_id} not found.")

            version_tag = target.version_tag
            session.query(ModelVersion).filter(
                ModelVersion.model_type == "DETECTOR",
                ModelVersion.is_active == True,
            ).update({"is_active": False})
            target.is_active = True
            session.commit()

        from src.core.model_manager import model_manager
        detector_weights = f"{version_tag}.engine"
        try:
            model_manager.load_detector(detector_weights)
        except Exception as e:
            logger.warning(f"Engine load fallback for detector {version_tag}: {e}")
            try:
                model_manager.load_detector(f"{version_tag}.pt")
            except Exception as e2:
                logger.error(f"Failed to load detector weights: {e2}")

        logger.info(f"Detector version #{version_id} ({version_tag}) activated.")
        return {
            "status": "SUCCESS",
            "message": f"Detector version #{version_id} successfully deployed",
            "deployed_version_id": version_id,
            "version_tag": version_tag,
            "is_active": True,
            "deployed_at": datetime.now(timezone.utc).isoformat(),
        }

    def rollback_detector_version(self) -> Dict[str, Any]:
        with Session(sync_engine) as session:
            active = session.query(ModelVersion).filter(
                ModelVersion.model_type == "DETECTOR",
                ModelVersion.is_active == True,
            ).first()
            active_id = active.id if active else 0

            prev = session.query(ModelVersion).filter(
                ModelVersion.model_type == "DETECTOR",
                ModelVersion.id != active_id,
            ).order_by(ModelVersion.id.desc()).first()

            if not prev:
                raise ValueError("No previous stable detector version found to rollback.")

            prev_id = prev.id

        self.deploy_detector_version(prev_id)
        return {
            "status": "SUCCESS",
            "message": f"Successfully rolled back to previous stable detector version #{prev_id}",
            "rolled_back_from": active_id,
            "active_version_id": prev_id,
            "version_tag": prev.version_tag,
        }

    def switch_detector_version(self, version_id: int) -> Dict[str, Any]:
        res = self.deploy_detector_version(version_id)
        return {
            "status": "SUCCESS",
            "message": f"Successfully switched active detector to version #{version_id}",
            "switched_to_version_id": version_id,
            "version_tag": res["version_tag"],
            "is_active": True,
        }

    def _infer_fallback_class_id(
        self,
        session: Session,
        fallback_id: int,
        candidate_id: Any,
        fb_code_to_id: Dict[str, int],
        cached_classifier: Dict[str, Any],
    ) -> Optional[int]:
        try:
            cand = session.query(CandidateEmbedding).filter(CandidateEmbedding.candidate_id == candidate_id).first()
            if not cand or not cand.s3_key:
                return None
            if "clf" not in cached_classifier:
                from src.core.model_manager import model_manager

                clf = model_manager.get_classifier()
                if clf is None:
                    cached_classifier["clf"] = None
                    return None
                w, b, class_rows = self.load_timo_weights_for_version(fallback_id)
                clf.timo_weights = w
                clf.timo_bias = b
                clf.classes = [r[2] or r[3] for r in class_rows]
                cached_classifier["clf"] = clf
            clf = cached_classifier.get("clf")
            if clf is None:
                return None
            raw_bytes = minio_client.download_file_bytes(cand.s3_key)
            if not raw_bytes:
                return None
            img_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            crop = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
            if crop is None:
                return None
            pred = clf.classify_crop(crop)
            top1 = pred.get("top1") or {}
            pred_code = top1.get("standard_code")
            return fb_code_to_id.get(pred_code) if pred_code else None
        except Exception as e:
            logger.warning(f"Fallback inference failed while relinking candidate {candidate_id}: {e}")
            return None

    def delete_model_version(self, version_id: int, model_type: str = "CLASSIFIER") -> Dict[str, Any]:
        model_type_norm = model_type.upper()
        deleted_artifacts: List[str] = []

        with Session(sync_engine) as session:
            target = session.query(ModelVersion).filter(
                ModelVersion.id == version_id,
                ModelVersion.model_type == model_type_norm,
            ).first()
            if not target:
                raise ValueError(f"{model_type_norm.title()} version #{version_id} not found.")
            if target.is_active:
                raise RuntimeError(
                    f"Cannot delete active {model_type_norm.lower()} version #{version_id} ({target.version_tag})."
                )

            total_versions = session.query(ModelVersion).filter(
                ModelVersion.model_type == model_type_norm,
            ).count()
            if total_versions <= 1:
                raise RuntimeError(f"Cannot delete the last remaining {model_type_norm.lower()} version.")

            fallback = None
            if model_type_norm == "CLASSIFIER":
                fallback = session.query(ModelVersion).filter(
                    ModelVersion.model_type == model_type_norm,
                    ModelVersion.id != version_id,
                    ModelVersion.version_tag == "classifier-v2.1",
                ).first()
            if not fallback:
                fallback = session.query(ModelVersion).filter(
                    ModelVersion.model_type == model_type_norm,
                    ModelVersion.id != version_id,
                    ModelVersion.is_active == True,
                ).first()
            if not fallback:
                fallback = session.query(ModelVersion).filter(
                    ModelVersion.model_type == model_type_norm,
                    ModelVersion.id != version_id,
                ).order_by(ModelVersion.id.desc()).first()

            relinked_records = 0
            if model_type_norm == "CLASSIFIER" and fallback:
                old_classes = session.execute(
                    select(ModelClass.id, ModelClass.sign_code).where(ModelClass.model_id == version_id)
                ).fetchall()
                old_class_ids = [r[0] for r in old_classes]
                old_id_to_code = {r[0]: r[1] for r in old_classes if r[1]}

                fb_classes = session.execute(
                    select(ModelClass.id, ModelClass.sign_code).where(ModelClass.model_id == fallback.id)
                ).fetchall()
                fb_code_to_id = {r[1]: r[0] for r in fb_classes if r[1]}

                al_filters = [ActiveLearningRecord.model_id == version_id]
                if old_class_ids:
                    al_filters.append(ActiveLearningRecord.class_id.in_(old_class_ids))
                al_records = session.query(ActiveLearningRecord).filter(or_(*al_filters)).all()

                cached_classifier: Dict[str, Any] = {}
                for rec in al_records:
                    old_code = old_id_to_code.get(rec.class_id) if rec.class_id is not None else None
                    new_cls_id = fb_code_to_id.get(old_code) if old_code else None
                    if new_cls_id is None and rec.candidate_id is not None:
                        new_cls_id = self._infer_fallback_class_id(
                            session=session,
                            fallback_id=fallback.id,
                            candidate_id=rec.candidate_id,
                            fb_code_to_id=fb_code_to_id,
                            cached_classifier=cached_classifier,
                        )
                    rec.class_id = new_cls_id
                    rec.model_id = fallback.id
                    relinked_records += 1

            cand_updated = session.query(CandidateEmbedding).filter(
                CandidateEmbedding.model_id == version_id,
            ).update({"model_id": fallback.id if fallback else None})
            relinked_records += int(cand_updated or 0)

            artifact_rows = session.execute(
                select(ModelArtifact.artifact_url).where(ModelArtifact.model_id == version_id)
            ).fetchall()
            candidate_paths = [r[0] for r in artifact_rows if r[0]]

            version_tag = target.version_tag
            session.delete(target)
            session.commit()

            for ap in candidate_paths:
                remaining = session.query(ModelArtifact).filter(ModelArtifact.artifact_url == ap).count()
                if remaining == 0:
                    path_obj = Path(ap)
                    if path_obj.is_file():
                        path_obj.unlink()
                        deleted_artifacts.append(ap)

        logger.info(
            f"Deleted {model_type_norm.lower()} version #{version_id} ({version_tag}), "
            f"relinked={relinked_records}, deleted_artifacts={len(deleted_artifacts)}"
        )
        return {
            "status": "SUCCESS",
            "message": f"{model_type_norm.title()} version #{version_id} ({version_tag}) deleted.",
            "deleted_version_id": version_id,
            "deleted_version_tag": version_tag,
            "relinked_records": relinked_records,
            "deleted_artifacts": deleted_artifacts,
        }




few_shot_manager = FewShotSupportManager()
