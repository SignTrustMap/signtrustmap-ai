from datetime import datetime, timezone
import time
from typing import Any, Dict, List, Optional, Tuple
from loguru import logger
import numpy as np
from sqlalchemy import or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session
import torch
from src.infrastructure.db import sync_engine
from src.infrastructure.minio_client import minio_client
from src.infrastructure.models import Backbone, EvaluationEmbedding, ModelClass, ModelEvaluationMetric


class Evaluator:
    def __init__(self, device: Optional[str] = None):
        self.device = torch.device(device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu"))

    def load_evaluation_dataset_with_meta(
        self,
        split: str = "TEST",
        backbone_tag: Optional[str] = None,
        class_code_to_index: Optional[Dict[str, int]] = None,
    ) -> Tuple[List[int], List[Optional[str]], torch.Tensor, torch.Tensor]:
        split_upper = split.upper()
        with Session(sync_engine) as session:
            stmt = (
                select(
                    EvaluationEmbedding.id,
                    EvaluationEmbedding.sign_code,
                    EvaluationEmbedding.class_index,
                    ModelClass.sign_code,
                    ModelClass.class_index,
                    EvaluationEmbedding.s3_key,
                    EvaluationEmbedding.embedding,
                )
                .outerjoin(Backbone, EvaluationEmbedding.backbone_id == Backbone.id)
                .outerjoin(ModelClass, EvaluationEmbedding.class_id == ModelClass.id)
                .where(EvaluationEmbedding.split == split_upper)
            )
            if backbone_tag:
                stmt = stmt.where(
                    or_(Backbone.backbone_tag == backbone_tag, EvaluationEmbedding.backbone_id.is_(None))
                )
            else:
                stmt = stmt.where(
                    or_(Backbone.is_active == True, EvaluationEmbedding.backbone_id.is_(None))
                )
            stmt = stmt.order_by(EvaluationEmbedding.id)
            rows = session.execute(stmt).fetchall()

        if not rows:
            logger.warning(f"No evaluation samples found for split: {split_upper}")
            return [], [], torch.empty((0, 512), dtype=torch.float32), torch.empty((0,), dtype=torch.long)

        eval_ids: List[int] = []
        target_indices: List[int] = []
        s3_keys: List[Optional[str]] = []
        emb_vectors: List[Any] = []
        for eval_id, ee_code, ee_idx, mc_code, mc_idx, sk, emb in rows:
            resolved_code = ee_code or mc_code
            if class_code_to_index is not None and resolved_code:
                if resolved_code not in class_code_to_index:
                    continue
                resolved_idx = class_code_to_index[resolved_code]
            else:
                resolved_idx = ee_idx if ee_idx is not None else mc_idx
            if resolved_idx is None:
                continue
            eval_ids.append(int(eval_id))
            target_indices.append(int(resolved_idx))
            s3_keys.append(sk)
            emb_vectors.append(emb)

        if not eval_ids:
            logger.warning(f"No evaluation samples matched target class mapping for split: {split_upper}")
            return [], [], torch.empty((0, 512), dtype=torch.float32), torch.empty((0,), dtype=torch.long)

        targets = torch.tensor(target_indices, dtype=torch.long)
        embs_np = np.array(emb_vectors, dtype=np.float32)
        features = torch.tensor(embs_np, dtype=torch.float32)
        features = features / torch.clamp(features.norm(dim=-1, keepdim=True), min=1e-8)
        logger.debug(f"Loaded {len(targets)} samples for split {split_upper} from PostgreSQL")
        return eval_ids, s3_keys, features, targets

    def load_evaluation_dataset(
        self,
        split: str = "TEST",
        backbone_tag: Optional[str] = None,
        class_code_to_index: Optional[Dict[str, int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, features, targets = self.load_evaluation_dataset_with_meta(
            split=split,
            backbone_tag=backbone_tag,
            class_code_to_index=class_code_to_index,
        )
        return features, targets

    def _run_batched_logits(
        self,
        features: torch.Tensor,
        weights: torch.Tensor,
        bias: torch.Tensor,
        batch_size: int = 1024,
    ) -> Tuple[torch.Tensor, float]:
        n_samples = features.shape[0]
        dev = self.device
        w = weights.to(dev).float()
        b = bias.to(dev).float()
        logits_list = []
        t0 = time.perf_counter()
        with torch.inference_mode():
            for i in range(0, n_samples, batch_size):
                batch_feat = features[i : i + batch_size].to(dev)
                logits_list.append((batch_feat @ w + b).cpu())
        latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, n_samples)
        return torch.cat(logits_list, dim=0), latency_ms

    def compare_classifier_weights(
        self,
        weights_before: torch.Tensor,
        bias_before: torch.Tensor,
        weights_after: torch.Tensor,
        bias_after: torch.Tensor,
        class_meta: Dict[int, Tuple[str, str]],
        split: str = "TEST",
        batch_size: int = 1024,
    ) -> Dict[str, Any]:
        class_code_to_index = {
            meta[0]: idx for idx, meta in class_meta.items() if meta and meta[0]
        } or None
        eval_ids, s3_keys, features, targets = self.load_evaluation_dataset_with_meta(
            split=split,
            class_code_to_index=class_code_to_index,
        )
        n_samples = len(targets)
        if n_samples == 0:
            return {
                "sample_count": 0,
                "overall": {},
                "class_deltas": [],
                "confusion_diffs": [],
                "sample_diffs": [],
                "summary": {
                    "total_samples": 0,
                    "improved_count": 0,
                    "regressed_count": 0,
                    "unchanged_count": 0,
                },
            }

        logits_before, lat_before = self._run_batched_logits(features, weights_before, bias_before, batch_size)
        logits_after, lat_after = self._run_batched_logits(features, weights_after, bias_after, batch_size)

        metrics_before = self.compute_metrics(logits_before, targets, latency_ms=lat_before)
        metrics_after = self.compute_metrics(logits_after, targets, latency_ms=lat_after)

        probs_before = torch.softmax(logits_before, dim=-1)
        probs_after = torch.softmax(logits_after, dim=-1)
        confs_before, preds_before = probs_before.max(dim=-1)
        confs_after, preds_after = probs_after.max(dim=-1)

        num_classes = max(int(logits_before.shape[-1]), int(logits_after.shape[-1]))
        class_deltas = []
        for c in range(num_classes):
            mask_t = targets == c
            support = int(mask_t.sum().item())
            if support == 0:
                continue

            def _cls_stats(preds_t: torch.Tensor) -> Tuple[float, float]:
                acc = float((preds_t[mask_t] == c).float().mean().item() * 100.0)
                tp = ((preds_t == c) & mask_t).sum().float()
                fp = ((preds_t == c) & (~mask_t)).sum().float()
                fn = ((preds_t != c) & mask_t).sum().float()
                prec = tp / (tp + fp + 1e-8)
                rec = tp / (tp + fn + 1e-8)
                f1 = float((2.0 * prec * rec / (prec + rec + 1e-8)).item())
                return round(acc, 2), round(f1, 4)

            acc_b, f1_b = _cls_stats(preds_before)
            acc_a, f1_a = _cls_stats(preds_after)
            sc, cname = class_meta.get(c, (f"CLASS_{c}", f"Class {c}"))
            class_deltas.append({
                "class_index": c,
                "sign_code": sc,
                "class_name": cname,
                "test_sample_count": support,
                "before_acc": acc_b,
                "after_acc": acc_a,
                "delta_acc": round(acc_a - acc_b, 2),
                "before_f1": f1_b,
                "after_f1": f1_a,
                "delta_f1": round(f1_a - f1_b, 4),
            })

        class_deltas.sort(key=lambda x: abs(x["delta_f1"]), reverse=True)

        cm_before = torch.zeros((num_classes, num_classes), dtype=torch.long)
        cm_after = torch.zeros((num_classes, num_classes), dtype=torch.long)
        cm_before.index_put_((targets, preds_before), torch.ones(n_samples, dtype=torch.long), accumulate=True)
        cm_after.index_put_((targets, preds_after), torch.ones(n_samples, dtype=torch.long), accumulate=True)

        diff_mask = cm_before != cm_after
        diff_indices = torch.nonzero(diff_mask, as_tuple=False)
        confusion_diffs = []
        for pair in diff_indices:
            tc, pc = int(pair[0].item()), int(pair[1].item())
            bc = int(cm_before[tc, pc].item())
            ac = int(cm_after[tc, pc].item())
            t_sc, _ = class_meta.get(tc, (f"CLASS_{tc}", ""))
            p_sc, _ = class_meta.get(pc, (f"CLASS_{pc}", ""))
            confusion_diffs.append({
                "true_class_index": tc,
                "true_sign_code": t_sc,
                "pred_class_index": pc,
                "pred_sign_code": p_sc,
                "before_count": bc,
                "after_count": ac,
                "delta_count": ac - bc,
            })
        confusion_diffs.sort(key=lambda x: abs(x["delta_count"]), reverse=True)

        sample_diffs = []
        improved_count = 0
        regressed_count = 0
        unchanged_count = 0
        targets_list = targets.tolist()
        pb_list = preds_before.tolist()
        pa_list = preds_after.tolist()
        cb_list = confs_before.tolist()
        ca_list = confs_after.tolist()

        for i in range(n_samples):
            t_idx = targets_list[i]
            pb_idx = pb_list[i]
            pa_idx = pa_list[i]
            ok_b = pb_idx == t_idx
            ok_a = pa_idx == t_idx
            if not ok_b and ok_a:
                ctype = "improved"
                improved_count += 1
            elif ok_b and not ok_a:
                ctype = "regressed"
                regressed_count += 1
            else:
                ctype = "unchanged"
                unchanged_count += 1

            sk = s3_keys[i]
            t_sc, t_name = class_meta.get(t_idx, (f"CLASS_{t_idx}", ""))
            pb_sc, pb_name = class_meta.get(pb_idx, (f"CLASS_{pb_idx}", ""))
            pa_sc, pa_name = class_meta.get(pa_idx, (f"CLASS_{pa_idx}", ""))
            sample_diffs.append({
                "eval_id": eval_ids[i],
                "s3_key": sk,
                "image_url": minio_client.build_public_url(sk) if sk else None,
                "change_type": ctype,
                "true_class": {"class_index": t_idx, "sign_code": t_sc, "class_name": t_name},
                "before": {
                    "class_index": pb_idx,
                    "sign_code": pb_sc,
                    "class_name": pb_name,
                    "confidence": round(float(cb_list[i]), 4),
                    "is_correct": ok_b,
                },
                "after": {
                    "class_index": pa_idx,
                    "sign_code": pa_sc,
                    "class_name": pa_name,
                    "confidence": round(float(ca_list[i]), 4),
                    "is_correct": ok_a,
                },
            })

        overall_items = [
            {
                "key": "top1_accuracy",
                "label": "Top-1 Accuracy",
                "before": metrics_before["top1_accuracy"],
                "after": metrics_after["top1_accuracy"],
                "delta": round(metrics_after["top1_accuracy"] - metrics_before["top1_accuracy"], 2),
                "unit": "%",
            },
            {
                "key": "top5_accuracy",
                "label": "Top-5 Accuracy",
                "before": metrics_before["top5_accuracy"],
                "after": metrics_after["top5_accuracy"],
                "delta": round(metrics_after["top5_accuracy"] - metrics_before["top5_accuracy"], 2),
                "unit": "%",
            },
            {
                "key": "macro_f1",
                "label": "Macro F1",
                "before": metrics_before["macro_f1"],
                "after": metrics_after["macro_f1"],
                "delta": round(metrics_after["macro_f1"] - metrics_before["macro_f1"], 4),
                "unit": None,
            },
            {
                "key": "latency_ms",
                "label": "Eval Latency / Sample",
                "before": metrics_before["latency_ms"],
                "after": metrics_after["latency_ms"],
                "delta": round(metrics_after["latency_ms"] - metrics_before["latency_ms"], 4),
                "unit": "ms",
            },
        ]

        return {
            "sample_count": n_samples,
            "overall": {
                "before": metrics_before,
                "after": metrics_after,
                "delta": {
                    "top1_accuracy": round(metrics_after["top1_accuracy"] - metrics_before["top1_accuracy"], 2),
                    "top5_accuracy": round(metrics_after["top5_accuracy"] - metrics_before["top5_accuracy"], 2),
                    "macro_f1": round(metrics_after["macro_f1"] - metrics_before["macro_f1"], 4),
                },
            },
            "overall_items": overall_items,
            "class_deltas": class_deltas,
            "confusion_diffs": confusion_diffs,
            "sample_diffs": sample_diffs,
            "summary": {
                "total_samples": n_samples,
                "improved_count": improved_count,
                "regressed_count": regressed_count,
                "unchanged_count": unchanged_count,
            },
        }

    def compute_metrics(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        latency_ms: float = 0.0,
    ) -> Dict[str, float]:
        if logits.numel() == 0 or targets.numel() == 0:
            return {
                "top1_accuracy": 0.0,
                "top5_accuracy": 0.0,
                "macro_f1": 0.0,
                "latency_ms": latency_ms,
            }

        preds = logits.argmax(dim=-1)
        top1_acc = float((preds == targets).float().mean().item() * 100.0)

        k = min(5, logits.shape[-1])
        _, top5_idx = logits.topk(k, dim=-1)
        top5_acc = float((top5_idx == targets.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0)

        num_classes = logits.shape[-1]
        f1_list = []
        for c in range(num_classes):
            target_mask = targets == c
            if not target_mask.any():
                continue
            tp = ((preds == c) & target_mask).sum().float()
            fp = ((preds == c) & (~target_mask)).sum().float()
            fn = ((preds != c) & target_mask).sum().float()
            prec = tp / (tp + fp + 1e-8)
            rec = tp / (tp + fn + 1e-8)
            f1 = 2.0 * prec * rec / (prec + rec + 1e-8)
            f1_list.append(f1.item())
        macro_f1 = float(sum(f1_list) / max(1, len(f1_list)))

        return {
            "top1_accuracy": round(top1_acc, 2),
            "top5_accuracy": round(top5_acc, 2),
            "macro_f1": round(macro_f1, 4),
            "latency_ms": round(latency_ms, 4),
        }

    def evaluate_classifier_weights(
        self,
        weights: torch.Tensor,
        bias: torch.Tensor,
        split: str = "TEST",
        batch_size: int = 1024,
        backbone_tag: Optional[str] = None,
        class_code_to_index: Optional[Dict[str, int]] = None,
    ) -> Dict[str, float]:
        features, targets = self.load_evaluation_dataset(
            split=split,
            backbone_tag=backbone_tag,
            class_code_to_index=class_code_to_index,
        )
        n_samples = len(targets)
        if n_samples == 0:
            return {"top1_accuracy": 0.0, "top5_accuracy": 0.0, "macro_f1": 0.0, "latency_ms": 0.0}

        dev = self.device
        w = weights.to(dev).float()
        b = bias.to(dev).float()

        logits_list = []
        t0 = time.perf_counter()
        with torch.inference_mode():
            for i in range(0, n_samples, batch_size):
                batch_feat = features[i : i + batch_size].to(dev)
                batch_logits = batch_feat @ w + b
                logits_list.append(batch_logits.cpu())

        total_time_ms = (time.perf_counter() - t0) * 1000.0
        latency_ms = total_time_ms / max(1, n_samples)

        all_logits = torch.cat(logits_list, dim=0)
        metrics = self.compute_metrics(all_logits, targets, latency_ms=latency_ms)
        logger.info(
            f"Evaluation on {split} ({n_samples} samples): "
            f"Top1={metrics['top1_accuracy']}% Top5={metrics['top5_accuracy']}% F1={metrics['macro_f1']} Latency={metrics['latency_ms']}ms"
        )
        return metrics

    def persist_metrics(
        self,
        model_id: int,
        metrics: Dict[str, float],
        split: str = "test",
        note: Optional[str] = None,
    ) -> None:
        split_lower = split.lower()
        now = datetime.now(timezone.utc)
        records = [
            {
                "model_id": model_id,
                "metric_name": k,
                "metric_value": v,
                "split": split_lower,
                "note": note,
                "created_at": now,
            }
            for k, v in metrics.items()
        ]

        with Session(sync_engine) as session:
            for rec in records:
                stmt = insert(ModelEvaluationMetric).values(**rec)
                stmt = stmt.on_conflict_do_update(
                    index_elements=["model_id", "metric_name", "split"],
                    set_={
                        "metric_value": stmt.excluded.metric_value,
                        "note": stmt.excluded.note,
                        "created_at": stmt.excluded.created_at,
                    },
                )
                session.execute(stmt)
            session.commit()
        logger.debug(f"Persisted {len(records)} evaluation metrics for model_id={model_id} split={split_lower}")

    def evaluate_and_persist(
        self,
        model_id: int,
        weights: torch.Tensor,
        bias: torch.Tensor,
        split: str = "TEST",
        note: Optional[str] = None,
        backbone_tag: Optional[str] = None,
        class_code_to_index: Optional[Dict[str, int]] = None,
    ) -> Dict[str, float]:
        metrics = self.evaluate_classifier_weights(
            weights=weights,
            bias=bias,
            split=split,
            backbone_tag=backbone_tag,
            class_code_to_index=class_code_to_index,
        )
        self.persist_metrics(model_id=model_id, metrics=metrics, split=split, note=note)
        return metrics

    def get_metrics_for_model(self, model_id: int, split: Optional[str] = None) -> List[Dict[str, Any]]:
        with Session(sync_engine) as session:
            stmt = select(ModelEvaluationMetric).where(ModelEvaluationMetric.model_id == model_id)
            if split:
                stmt = stmt.where(ModelEvaluationMetric.split == split.lower())
            stmt = stmt.order_by(ModelEvaluationMetric.id.asc())
            rows = session.execute(stmt).scalars().all()
            return [
                {
                    "metric_name": r.metric_name,
                    "metric_value": r.metric_value,
                    "split": r.split,
                    "note": r.note,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ]


evaluator = Evaluator()
