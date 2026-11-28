import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
from typing import Any, Dict, List
from loguru import logger
import numpy as np
import torch
import torch.nn.functional as F

from src.core.active_learning.benchmark_runner import (
    DEFAULT_EVIDENCE_DIR,
    load_baseline_components,
    load_candidate_pool,
    split_stm_pool_and_test,
)
from src.core.active_learning.hybrid_selector import HybridALSelector
from src.core.active_learning.strategies.fdal import FDALSelector
from src.core.active_learning.strategies.r3_cec import R3CECSelector
from src.core.evaluator import Evaluator
from src.core.few_shot_manager import few_shot_manager

ABLATION_CONFIGS: List[Dict[str, Any]] = [
    {"name": "Full Hybrid (Ours)", "group": "component", "params": {"w_ent": 0.08, "w_fdal": 0.85, "w_nov": 0.02, "w_r3": 0.04, "w_res": 0.01, "lambda_div": 0.005, "class_decay": 0.001}},
    {"name": "w/o FDAL", "group": "component", "params": {"w_ent": 0.08, "w_fdal": 0.0, "w_nov": 0.02, "w_r3": 0.04, "w_res": 0.01, "lambda_div": 0.005, "class_decay": 0.001}},
    {"name": "w/o Entropy", "group": "component", "params": {"w_ent": 0.0, "w_fdal": 0.85, "w_nov": 0.02, "w_r3": 0.04, "w_res": 0.01, "lambda_div": 0.005, "class_decay": 0.001}},
    {"name": "w/o Support-Novelty", "group": "component", "params": {"w_ent": 0.08, "w_fdal": 0.85, "w_nov": 0.0, "w_r3": 0.04, "w_res": 0.01, "lambda_div": 0.005, "class_decay": 0.001}},
    {"name": "w/o R3-CEC & Residual", "group": "component", "params": {"w_ent": 0.08, "w_fdal": 0.85, "w_nov": 0.02, "w_r3": 0.0, "w_res": 0.0, "lambda_div": 0.005, "class_decay": 0.001}},
    {"name": "w/o Batch Diversity MMR", "group": "component", "params": {"w_ent": 0.08, "w_fdal": 0.85, "w_nov": 0.02, "w_r3": 0.04, "w_res": 0.01, "lambda_div": 0.0, "class_decay": 0.001}},
    {"name": "w/o Soft Class-Decay", "group": "component", "params": {"w_ent": 0.08, "w_fdal": 0.85, "w_nov": 0.02, "w_r3": 0.04, "w_res": 0.01, "lambda_div": 0.005, "class_decay": 0.0}},
    {"name": "class_decay=0.002", "group": "sensitivity_class_decay", "params": {"w_ent": 0.08, "w_fdal": 0.85, "w_nov": 0.02, "w_r3": 0.04, "w_res": 0.01, "lambda_div": 0.005, "class_decay": 0.002}},
    {"name": "class_decay=0.005", "group": "sensitivity_class_decay", "params": {"w_ent": 0.08, "w_fdal": 0.85, "w_nov": 0.02, "w_r3": 0.04, "w_res": 0.01, "lambda_div": 0.005, "class_decay": 0.005}},
    {"name": "class_decay=0.010", "group": "sensitivity_class_decay", "params": {"w_ent": 0.08, "w_fdal": 0.85, "w_nov": 0.02, "w_r3": 0.04, "w_res": 0.01, "lambda_div": 0.005, "class_decay": 0.010}},
    {"name": "lambda_div=0.001", "group": "sensitivity_lambda_div", "params": {"w_ent": 0.08, "w_fdal": 0.85, "w_nov": 0.02, "w_r3": 0.04, "w_res": 0.01, "lambda_div": 0.001, "class_decay": 0.001}},
    {"name": "lambda_div=0.010", "group": "sensitivity_lambda_div", "params": {"w_ent": 0.08, "w_fdal": 0.85, "w_nov": 0.02, "w_r3": 0.04, "w_res": 0.01, "lambda_div": 0.010, "class_decay": 0.001}},
    {"name": "lambda_div=0.020", "group": "sensitivity_lambda_div", "params": {"w_ent": 0.08, "w_fdal": 0.85, "w_nov": 0.02, "w_r3": 0.04, "w_res": 0.01, "lambda_div": 0.020, "class_decay": 0.001}},
    {"name": "weights=(0.80,0.10,0.05) Balanced", "group": "sensitivity_weights", "params": {"w_ent": 0.10, "w_fdal": 0.80, "w_nov": 0.03, "w_r3": 0.05, "w_res": 0.02, "lambda_div": 0.005, "class_decay": 0.001}},
    {"name": "weights=(0.90,0.05,0.02) Boundary-heavy", "group": "sensitivity_weights", "params": {"w_ent": 0.05, "w_fdal": 0.90, "w_nov": 0.01, "w_r3": 0.02, "w_res": 0.01, "lambda_div": 0.005, "class_decay": 0.001}},
]


def run_ablation_study(
    rounds: int = 5,
    budget_per_round: int = 20,
    test_ratio: float = 0.3,
    split_seed: int = 1,
    model_id: int = 2,
    device_str: str = None,
) -> Dict[str, Any]:
    device = torch.device(device_str if device_str else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    logger.info(f"Running Hybrid AL Ablation Study on device: {device}")

    evaluator = Evaluator(device=str(device))
    base_keys, base_labels, text_emb, anchors = load_baseline_components(model_id=model_id, device=device)
    full_stm_pool = load_candidate_pool(model_id=model_id)
    candidate_pool, stm_test_pool = split_stm_pool_and_test(
        full_stm_pool,
        test_ratio=test_ratio,
        split_seed=split_seed,
    )

    test_features = torch.tensor(
        np.array([item["embedding"] for item in stm_test_pool], dtype=np.float32),
        device=device,
    )
    test_targets = torch.tensor(
        [int(item["class_index"]) for item in stm_test_pool],
        dtype=torch.long,
        device=device,
    )
    num_classes = int(text_emb.shape[0])

    w_base, b_base = few_shot_manager.compute_timo_classifier(
        support_features=base_keys,
        support_labels=base_labels,
        text_features=text_emb,
        device=device,
    )
    logits_base = test_features @ w_base + b_base
    base_metrics = evaluator.compute_metrics(logits_base, test_targets, latency_ms=0.0)

    fdal_selector = FDALSelector(device=device, optimization_steps=10)
    r3_cec_selector = R3CECSelector()
    hybrid_selector = HybridALSelector(
        fdal_selector=fdal_selector,
        r3_cec_selector=r3_cec_selector,
        device=device,
    )

    variants_results: List[Dict[str, Any]] = []

    for cfg in ABLATION_CONFIGS:
        v_name = cfg["name"]
        v_group = cfg["group"]
        v_params = cfg["params"]
        logger.info(f"--- Ablation Variant: {v_name} ---")

        unlabeled_indices = list(range(len(candidate_pool)))
        current_keys = base_keys.clone()
        current_labels = base_labels.clone()
        current_w = w_base.clone()
        current_b = b_base.clone()
        current_anchors = anchors.clone()

        labeled_counts: Dict[int, int] = {c: 0 for c in range(num_classes)}
        for lbl in base_labels.cpu().tolist():
            labeled_counts[lbl] = labeled_counts.get(lbl, 0) + 1
        sampled_classes_set = set()

        rounds_out: List[Dict[str, Any]] = [
            {
                "round": 0,
                "cumulative_budget": 0,
                "top1_acc": base_metrics["top1_accuracy"],
                "top5_acc": base_metrics["top5_accuracy"],
                "macro_f1": base_metrics["macro_f1"],
                "class_coverage": 0,
                "selection_latency_ms": 0.0,
            }
        ]

        for r_idx in range(1, rounds + 1):
            cur_unlabeled_feats = np.array([candidate_pool[i]["embedding"] for i in unlabeled_indices], dtype=np.float32)
            feats_tensor = torch.tensor(cur_unlabeled_feats, device=device)

            t_sel_0 = time.perf_counter()
            with torch.inference_mode():
                cand_logits = feats_tensor @ current_w + current_b
                cand_probs_t = F.softmax(cand_logits, dim=-1)
                cand_preds = cand_logits.argmax(dim=-1).cpu().tolist()

            selected_local_indices = hybrid_selector.select_query_batch_soft_fusion(
                visual_features=feats_tensor,
                probabilities=cand_probs_t,
                predicted_classes=cand_preds,
                timo_weights=current_w,
                timo_bias=current_b,
                anchors=current_anchors,
                labeled_features=current_keys,
                labeled_counts=labeled_counts,
                query_budget=budget_per_round,
                **v_params,
            )
            t_sel = (time.perf_counter() - t_sel_0) * 1000.0

            actual_selected = [unlabeled_indices[i] for i in selected_local_indices]
            for p_idx in actual_selected:
                c_idx = candidate_pool[p_idx]["class_index"]
                sampled_classes_set.add(c_idx)
                labeled_counts[c_idx] = labeled_counts.get(c_idx, 0) + 1

            new_keys_tensor = torch.tensor(
                np.array([candidate_pool[i]["embedding"] for i in actual_selected]),
                device=device,
                dtype=torch.float32,
            )
            new_labels_tensor = torch.tensor(
                [candidate_pool[i]["class_index"] for i in actual_selected],
                device=device,
                dtype=torch.long,
            )
            current_keys = torch.cat([current_keys, new_keys_tensor], dim=0)
            current_labels = torch.cat([current_labels, new_labels_tensor], dim=0)
            unlabeled_indices = [idx for i, idx in enumerate(unlabeled_indices) if i not in selected_local_indices]

            current_w, current_b = few_shot_manager.compute_timo_classifier(
                support_features=current_keys,
                support_labels=current_labels,
                text_features=text_emb,
                device=device,
            )
            current_anchors = fdal_selector.compute_anchors_from_support(
                support_features=current_keys,
                support_labels=current_labels,
                num_classes=num_classes,
                fallback_anchors=current_anchors,
            )

            with torch.inference_mode():
                logits_eval = test_features @ current_w + current_b
                metrics = evaluator.compute_metrics(logits_eval, test_targets, latency_ms=0.0)

            rounds_out.append({
                "round": r_idx,
                "cumulative_budget": r_idx * budget_per_round,
                "top1_acc": metrics["top1_accuracy"],
                "top5_acc": metrics["top5_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "class_coverage": len(sampled_classes_set),
                "selection_latency_ms": round(t_sel, 2),
            })

            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        r5 = rounds_out[-1]
        mean_t1 = round(float(np.mean([r["top1_acc"] for r in rounds_out[1:]])), 2)
        mean_f1 = round(float(np.mean([r["macro_f1"] for r in rounds_out[1:]])), 4)
        logger.info(
            f"[{v_name}] R5 Top-1={r5['top1_acc']}%, Top-5={r5['top5_acc']}%, "
            f"Macro F1={r5['macro_f1']}, Avg(R1-R5) Top-1={mean_t1}%"
        )
        variants_results.append({
            "name": v_name,
            "group": v_group,
            "params": v_params,
            "r5_top1_acc": r5["top1_acc"],
            "r5_top5_acc": r5["top5_acc"],
            "r5_macro_f1": r5["macro_f1"],
            "r5_class_coverage": r5["class_coverage"],
            "avg_r1_r5_top1": mean_t1,
            "avg_r1_r5_macro_f1": mean_f1,
            "rounds": rounds_out,
        })

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "baseline_r0": base_metrics,
        "config": {
            "rounds": rounds,
            "budget_per_round": budget_per_round,
            "total_budget": rounds * budget_per_round,
            "candidate_pool_size": len(candidate_pool),
            "test_sample_count": len(stm_test_pool),
            "num_classes": num_classes,
            "test_ratio": test_ratio,
            "split_seed": split_seed,
        },
        "variants": variants_results,
    }


def write_ablation_report(data: Dict[str, Any], out_path: Path) -> None:
    base = data["baseline_r0"]
    cfg = data["config"]
    variants = data["variants"]
    full = variants[0]

    lines = [
        "# Hybrid Active Learning Ablation & Sensitivity Report",
        "",
        f"- **Dataset**: STM 70/30 Stratified Split (`{cfg['candidate_pool_size']}` pool / `{cfg['test_sample_count']}` test, `split_seed={cfg['split_seed']}`)",
        f"- **Protocol**: `{cfg['rounds']}` rounds × `{cfg['budget_per_round']}` samples/round = `{cfg['total_budget']}` total budget",
        f"- **Round 0 Base**: Top-1 = **{base['top1_accuracy']}%** | Top-5 = **{base['top5_accuracy']}%** | Macro F1 = **{base['macro_f1']}**",
        "",
        "## 1. Component Ablation & Hyperparameter Sensitivity (R5 & Avg R1-R5)",
        "",
        "| Group | Variant | R5 Top-1 | Δ vs Full | R5 Top-5 | R5 Macro F1 | Avg(R1-R5) Top-1 | Classes |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for v in variants:
        delta = v["r5_top1_acc"] - full["r5_top1_acc"]
        lines.append(
            f"| {v['group']} | **{v['name']}** | {v['r5_top1_acc']:.2f}% | {delta:+.2f}% | "
            f"{v['r5_top5_acc']:.2f}% | {v['r5_macro_f1']:.4f} | {v['avg_r1_r5_top1']:.2f}% | {v['r5_class_coverage']} |"
        )

    lines.extend([
        "",
        "## 2. Round-by-Round Top-1 Accuracy (%)",
        "",
        "| Variant | R0 | R1 (20) | R2 (40) | R3 (60) | R4 (80) | R5 (100) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for v in variants:
        vals = " | ".join(f"{r['top1_acc']:.2f}%" for r in v["rounds"])
        lines.append(f"| **{v['name']}** | {vals} |")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--test-ratio", type=float, default=0.3)
    parser.add_argument("--split-seed", type=int, default=1)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_EVIDENCE_DIR))
    args = parser.parse_args()

    res = run_ablation_study(
        rounds=args.rounds,
        budget_per_round=args.budget,
        test_ratio=args.test_ratio,
        split_seed=args.split_seed,
        device_str=args.device,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "al_ablation_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    logger.info(f"Saved ablation JSON to {json_path}")

    report_path = out_dir / "al_ablation_report.md"
    write_ablation_report(res, report_path)
    logger.info(f"Saved ablation report to {report_path}")


if __name__ == "__main__":
    main()
