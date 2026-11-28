import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple
from loguru import logger
import numpy as np
import optuna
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


def run_bayesian_optimization(
    n_trials: int = 50,
    rounds: int = 5,
    budget_per_round: int = 20,
    test_ratio: float = 0.3,
    split_seed: int = 1,
    model_id: int = 2,
    device_str: str = "cuda:0",
) -> Dict[str, Any]:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    logger.info(f"Starting Bayesian Optimization for Hybrid Weights on {device} (n_trials={n_trials})")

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

    init_pool_feats = np.array([item["embedding"] for item in candidate_pool], dtype=np.float32)
    init_feats_t = torch.tensor(init_pool_feats, device=device)
    with torch.inference_mode():
        init_logits = init_feats_t @ w_base + b_base
        init_probs_t = F.softmax(init_logits, dim=-1)
        init_preds = init_logits.argmax(dim=-1).cpu().tolist()

    logger.info("Precomputing Round 1 static FDAL scores for candidate pool...")
    round1_fdal_res = fdal_selector.score_candidates_batch(
        visual_embeddings=init_feats_t,
        predicted_classes=init_preds,
        class_probabilities=list(init_probs_t),
        timo_weights=w_base,
        timo_bias=b_base,
        anchors=anchors,
        reference_prior=None,
    )
    logger.info(f"Round 1 FDAL precomputed for {len(round1_fdal_res)} candidates.")

    def evaluate_params(
        w_fdal: float,
        w_ent: float,
        w_r3: float,
        w_nov: float,
        w_res: float,
        lambda_div: float,
        class_decay: float,
    ) -> Dict[str, Any]:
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

        round_metrics: List[Dict[str, Any]] = []

        for r_idx in range(1, rounds + 1):
            cur_unlabeled_feats = np.array([candidate_pool[i]["embedding"] for i in unlabeled_indices], dtype=np.float32)
            feats_tensor = torch.tensor(cur_unlabeled_feats, device=device)

            with torch.inference_mode():
                cand_logits = feats_tensor @ current_w + current_b
                cand_probs_t = F.softmax(cand_logits, dim=-1)
                cand_preds = cand_logits.argmax(dim=-1).cpu().tolist()

            r1_fdal = [round1_fdal_res[i] for i in unlabeled_indices] if r_idx == 1 else None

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
                w_fdal=w_fdal,
                w_ent=w_ent,
                w_r3=w_r3,
                w_nov=w_nov,
                w_res=w_res,
                lambda_div=lambda_div,
                class_decay=class_decay,
                fdal_results=r1_fdal,
            )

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

            current_w, current_b = few_shot_manager.compute_timo_classifier(
                support_features=current_keys,
                support_labels=current_labels,
                text_features=text_emb,
                device=device,
            )

            with torch.inference_mode():
                eval_logits = test_features @ current_w + current_b
                m = evaluator.compute_metrics(eval_logits, test_targets, latency_ms=0.0)

            round_metrics.append({
                "round": r_idx,
                "top1_acc": float(m["top1_accuracy"]),
                "top5_acc": float(m["top5_accuracy"]),
                "macro_f1": float(m["macro_f1"]),
                "class_coverage": len(sampled_classes_set),
            })

            unlabeled_indices = [idx for idx in unlabeled_indices if idx not in actual_selected]
            del feats_tensor, cand_logits, cand_probs_t, new_keys_tensor, new_labels_tensor, eval_logits

        final_m = round_metrics[-1]
        avg_top1 = sum(rm["top1_acc"] for rm in round_metrics) / len(round_metrics)

        del current_keys, current_labels, current_w, current_b, current_anchors
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return {
            "r5_top1": final_m["top1_acc"],
            "r5_top5": final_m["top5_acc"],
            "r5_macro_f1": final_m["macro_f1"],
            "r5_coverage": final_m["class_coverage"],
            "avg_top1": avg_top1,
            "rounds": round_metrics,
        }

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=split_seed)
    study = optuna.create_study(
        study_name="hybrid_al_bayesian_optimization",
        directions=["maximize", "maximize", "maximize"],
        sampler=sampler,
    )

    study.enqueue_trial({
        "w_fdal_raw": 0.85,
        "w_ent_raw": 0.08,
        "w_r3_raw": 0.04,
        "w_nov_raw": 0.02,
        "w_res_raw": 0.01,
        "lambda_div": 0.005,
        "class_decay": 0.001,
    })

    trial_records: List[Dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> Tuple[float, float, float]:
        w_fdal_raw = trial.suggest_float("w_fdal_raw", 0.65, 0.95)
        w_ent_raw = trial.suggest_float("w_ent_raw", 0.01, 0.20)
        w_r3_raw = trial.suggest_float("w_r3_raw", 0.01, 0.15)
        w_nov_raw = trial.suggest_float("w_nov_raw", 0.005, 0.10)
        w_res_raw = trial.suggest_float("w_res_raw", 0.005, 0.08)

        total_w = w_fdal_raw + w_ent_raw + w_r3_raw + w_nov_raw + w_res_raw
        w_fdal = float(w_fdal_raw / total_w)
        w_ent = float(w_ent_raw / total_w)
        w_r3 = float(w_r3_raw / total_w)
        w_nov = float(w_nov_raw / total_w)
        w_res = float(w_res_raw / total_w)

        lambda_div = trial.suggest_float("lambda_div", 0.0005, 0.02, log=True)
        class_decay = trial.suggest_float("class_decay", 0.0001, 0.005, log=True)

        res = evaluate_params(
            w_fdal=w_fdal,
            w_ent=w_ent,
            w_r3=w_r3,
            w_nov=w_nov,
            w_res=w_res,
            lambda_div=lambda_div,
            class_decay=class_decay,
        )

        record = {
            "trial_id": trial.number,
            "params": {
                "w_fdal": round(w_fdal, 4),
                "w_ent": round(w_ent, 4),
                "w_r3": round(w_r3, 4),
                "w_nov": round(w_nov, 4),
                "w_res": round(w_res, 4),
                "lambda_div": round(lambda_div, 6),
                "class_decay": round(class_decay, 6),
            },
            "r5_top1": res["r5_top1"],
            "r5_top5": res["r5_top5"],
            "r5_macro_f1": res["r5_macro_f1"],
            "r5_coverage": res["r5_coverage"],
            "avg_top1": res["avg_top1"],
        }
        trial_records.append(record)
        logger.info(
            f"Trial {trial.number:2d}/{n_trials} | "
            f"Top-1: {res['r5_top1']:.2f}% | Top-5: {res['r5_top5']:.2f}% | "
            f"F1: {res['r5_macro_f1']:.4f} | "
            f"w_fdal={w_fdal:.3f}, w_ent={w_ent:.3f}, w_r3={w_r3:.3f}, lambda={lambda_div:.4f}"
        )

        return res["r5_top1"], res["r5_top5"], res["r5_macro_f1"]

    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials)
    total_time_s = time.perf_counter() - t0

    pareto_trials = study.best_trials
    logger.info(f"Bayesian Optimization finished in {total_time_s:.1f}s. Found {len(pareto_trials)} Pareto optimal trials.")

    pareto_records = []
    for pt in pareto_trials:
        matched = next((tr for tr in trial_records if tr["trial_id"] == pt.number), None)
        if matched:
            pareto_records.append(matched)

    pareto_records.sort(key=lambda r: (r["r5_top1"], r["r5_top5"], r["r5_macro_f1"]), reverse=True)

    summary_data = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_trials": n_trials,
        "elapsed_seconds": round(total_time_s, 2),
        "device": str(device),
        "baseline_r0": {
            "top1_acc": base_metrics["top1_accuracy"],
            "top5_acc": base_metrics["top5_accuracy"],
            "macro_f1": base_metrics["macro_f1"],
        },
        "pareto_optimal_count": len(pareto_records),
        "pareto_trials": pareto_records,
        "all_trials": trial_records,
    }

    out_dir = DEFAULT_EVIDENCE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "al_bayesian_optimization_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    report_path = out_dir / "al_bayesian_optimization_report.md"
    _generate_markdown_report(summary_data, report_path)
    logger.info(f"Saved Bayesian optimization results to {json_path} and report to {report_path}")

    return summary_data


def _generate_markdown_report(data: Dict[str, Any], path: Path) -> None:
    lines = [
        "# Hybrid AL Bayesian Optimization Report (Pareto Frontier)",
        "",
        f"- **Generated At**: `{data['generated_at']}`",
        f"- **Device**: `{data['device']}` | **Total Trials**: `{data['total_trials']}` | **Time**: `{data['elapsed_seconds']}s`",
        f"- **Round 0 Base**: Top-1 = **{data['baseline_r0']['top1_acc']:.2f}%** | Top-5 = **{data['baseline_r0']['top5_acc']:.2f}%** | Macro F1 = **{data['baseline_r0']['macro_f1']:.4f}**",
        "",
        "## 1. Top Pareto-Optimal Configurations",
        "",
        "| Rank | Trial | R5 Top-1 | R5 Top-5 | R5 Macro F1 | Coverage | w_fdal | w_ent | w_r3 | w_nov | w_res | lambda_div | class_decay |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for rank, rec in enumerate(data.get("pareto_trials", []), start=1):
        p = rec["params"]
        lines.append(
            f"| **#{rank}** | {rec['trial_id']} | **{rec['r5_top1']:.2f}%** | **{rec['r5_top5']:.2f}%** | "
            f"**{rec['r5_macro_f1']:.4f}** | {rec['r5_coverage']} | "
            f"{p['w_fdal']:.3f} | {p['w_ent']:.3f} | {p['w_r3']:.3f} | {p['w_nov']:.3f} | {p['w_res']:.3f} | "
            f"{p['lambda_div']:.4f} | {p['class_decay']:.4f} |"
        )

    lines.extend([
        "",
        "## 2. All Trials Summary",
        "",
        "| Trial | R5 Top-1 | R5 Top-5 | R5 Macro F1 | Coverage | Avg Top-1 | w_fdal | w_ent | w_r3 | lambda_div | class_decay |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    sorted_all = sorted(data.get("all_trials", []), key=lambda r: (r["r5_top1"], r["r5_top5"], r["r5_macro_f1"]), reverse=True)
    for rec in sorted_all:
        p = rec["params"]
        lines.append(
            f"| {rec['trial_id']} | {rec['r5_top1']:.2f}% | {rec['r5_top5']:.2f}% | "
            f"{rec['r5_macro_f1']:.4f} | {rec['r5_coverage']} | {rec['avg_top1']:.2f}% | "
            f"{p['w_fdal']:.3f} | {p['w_ent']:.3f} | {p['w_r3']:.3f} | {p['lambda_div']:.4f} | {p['class_decay']:.4f} |"
        )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bayesian Optimization for Hybrid Active Learning Weights")
    parser.add_argument("--trials", type=int, default=50, help="Number of Optuna trials")
    parser.add_argument("--device", type=str, default="cuda:0", help="Execution device (cuda:0 or cpu)")
    args = parser.parse_args()

    run_bayesian_optimization(n_trials=args.trials, device_str=args.device)
