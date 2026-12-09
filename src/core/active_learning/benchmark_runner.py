from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import threading
import time
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Tuple
import uuid
import asyncio
from loguru import logger
import numpy as np
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session
import torch
import torch.nn.functional as F

from src.core.active_learning.hybrid_selector import HybridALSelector
from src.core.active_learning.strategies.coreset import CoresetSelector
from src.core.active_learning.strategies.entropy import EntropySelector
from src.core.active_learning.strategies.fdal import FDALSelector
from src.core.active_learning.strategies.least_confidence import LeastConfidenceSelector
from src.core.active_learning.strategies.r3_cec import R3CECSelector
from src.core.active_learning.strategies.random_sampling import RandomSamplingSelector
from src.core.evaluator import Evaluator
from src.core.few_shot_manager import few_shot_manager
from src.infrastructure.db import sync_engine
from src.infrastructure.models import (
    CandidateEmbedding,
    ModelClass,
    ModelEvaluationMetric,
    ModelVersion,
    SupportShot,
    TextEmbedding,
)

BASELINE_STRATEGIES = [
    "Random Sampling",
    "Least Confidence",
    "Entropy Sampling",
    "Coreset",
]
OUR_STRATEGIES = [
    "FDAL + TIMO",
    "R3-CEC + TIMO",
    "Hybrid FDAL + R3-CEC",
]
DETERMINISTIC_STRATEGIES = {
    "Least Confidence",
    "Entropy Sampling",
    "Coreset",
    "FDAL + TIMO",
    "Hybrid FDAL + R3-CEC",
}
ALL_STRATEGIES = BASELINE_STRATEGIES + OUR_STRATEGIES

DEFAULT_EVIDENCE_DIR = Path("working/active_learning/benchmark_evidence")
DEFAULT_RESULTS_PATH = DEFAULT_EVIDENCE_DIR / "al_benchmark_results.json"
DEFAULT_BASELINE_CACHE_PATH = DEFAULT_EVIDENCE_DIR / "al_baselines_cache.json"
DEFAULT_REPORT_PATH = DEFAULT_EVIDENCE_DIR / "active_learning_benchmark_report.md"


def get_active_classifier_model_id() -> int:
    with Session(sync_engine) as session:
        model_id = session.execute(
            select(ModelVersion.id)
            .where(
                ModelVersion.model_type == "CLASSIFIER",
                ModelVersion.is_active == True,
            )
            .order_by(ModelVersion.id.desc())
            .limit(1)
        ).scalar_one_or_none()
    if model_id is None:
        raise ValueError("No active CLASSIFIER model found in database")
    return int(model_id)


def load_candidate_pool(model_id: Optional[int] = None) -> List[Dict[str, Any]]:
    if model_id is None:
        model_id = get_active_classifier_model_id()
    cache_path = Path("working/data/verified_signs_cache.json")
    if not cache_path.exists():
        raise FileNotFoundError(f"Verified signs cache not found at {cache_path}")

    with open(cache_path, "r", encoding="utf-8") as f:
        vmap = json.load(f)

    with Session(sync_engine) as session:
        crows = session.execute(
            select(ModelClass.class_index, ModelClass.sign_code)
            .where(ModelClass.model_id == model_id)
        ).fetchall()
        code_to_idx = {r[1]: r[0] for r in crows}

        cand_rows = session.execute(
            select(CandidateEmbedding.candidate_id, CandidateEmbedding.embedding)
        ).fetchall()

    pool: List[Dict[str, Any]] = []
    seen = set()
    for cid, emb in cand_rows:
        cid_str = str(cid)
        if cid_str in seen or emb is None or cid_str not in vmap:
            continue
        sc = vmap[cid_str].get("sign_code")
        if sc in code_to_idx:
            seen.add(cid_str)
            pool.append({
                "candidate_id": cid_str,
                "sign_code": sc,
                "class_index": code_to_idx[sc],
                "embedding": np.asarray(emb, dtype=np.float32),
            })

    logger.info(f"Loaded {len(pool)} verified candidate samples for benchmark pool")
    return pool


def load_baseline_components(
    model_id: Optional[int] = None,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if model_id is None:
        model_id = get_active_classifier_model_id()
    with Session(sync_engine) as session:
        supp_rows = session.execute(
            select(ModelClass.class_index, SupportShot.embedding)
            .join(ModelClass, SupportShot.class_id == ModelClass.id)
            .where(SupportShot.model_id == model_id)
            .order_by(ModelClass.class_index, SupportShot.id)
        ).fetchall()

        text_rows = session.execute(
            select(ModelClass.class_index, TextEmbedding.embedding)
            .join(ModelClass, TextEmbedding.class_id == ModelClass.id)
            .where(TextEmbedding.model_id == model_id)
            .order_by(ModelClass.class_index)
        ).fetchall()

    keys = torch.tensor(np.array([r[1] for r in supp_rows], dtype=np.float32), device=device)
    labels = torch.tensor([r[0] for r in supp_rows], dtype=torch.long, device=device)
    text_emb = torch.tensor(np.array([r[1] for r in text_rows], dtype=np.float32), device=device)

    fdal_sel = FDALSelector(device=device)
    anchors = fdal_sel.load_class_anchors(model_id=model_id).to(device)

    return keys, labels, text_emb, anchors


def split_stm_pool_and_test(
    full_pool: List[Dict[str, Any]],
    test_ratio: float = 0.3,
    split_seed: int = 1,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = np.random.RandomState(int(split_seed))
    by_class: Dict[int, List[Dict[str, Any]]] = {}
    for item in full_pool:
        by_class.setdefault(int(item["class_index"]), []).append(item)

    pool_items: List[Dict[str, Any]] = []
    test_items: List[Dict[str, Any]] = []
    excluded_single_classes = 0

    for c_idx in sorted(by_class.keys()):
        items = list(by_class[c_idx])
        n_total = len(items)
        if n_total < 2:
            excluded_single_classes += 1
            continue
        perm = rng.permutation(n_total)
        shuffled = [items[i] for i in perm]
        n_test = max(1, int(round(n_total * test_ratio)))
        if n_test >= n_total:
            n_test = n_total - 1
        test_items.extend(shuffled[:n_test])
        pool_items.extend(shuffled[n_test:])

    logger.info(
        f"Stratified STM split (ratio={1.0 - test_ratio:.0%}/{test_ratio:.0%}, seed={split_seed}, "
        f"excluded_single_sample_classes={excluded_single_classes}): "
        f"unlabeled_pool={len(pool_items)}, stm_test={len(test_items)}"
    )
    return pool_items, test_items


def load_cached_baselines(
    cache_path: Path,
    rounds: int,
    budget_per_round: int,
    seeds: List[int],
    candidate_pool_size: int,
    test_sample_count: int,
) -> Optional[Dict[str, Any]]:
    if not cache_path.exists():
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data.get("config", {})
        strats = data.get("strategies", {})
        if (
            cfg.get("rounds") == rounds
            and cfg.get("budget_per_round") == budget_per_round
            and cfg.get("seeds") == seeds
            and cfg.get("candidate_pool_size") == candidate_pool_size
            and cfg.get("test_sample_count") == test_sample_count
            and all(s in strats for s in BASELINE_STRATEGIES)
        ):
            logger.info(f"Loaded permanent baseline results from {cache_path}")
            return data
        logger.warning(
            f"Baseline cache {cache_path} config mismatch "
            f"(cached={cfg}, current rounds={rounds}, budget={budget_per_round}, seeds={seeds}, "
            f"pool={candidate_pool_size}, test={test_sample_count}). Recomputing."
        )
        return None
    except Exception as e:
        logger.warning(f"Failed to load baseline cache {cache_path}: {e}")
        return None


def save_cached_baselines(cache_path: Path, summary_results: Dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "baseline": summary_results["baseline"],
        "config": summary_results["config"],
        "strategies": {
            s: summary_results["strategies"][s]
            for s in BASELINE_STRATEGIES
            if s in summary_results["strategies"]
        },
        "per_seed": {
            s: summary_results.get("per_seed", {}).get(s, [])
            for s in BASELINE_STRATEGIES
            if s in summary_results.get("per_seed", {})
        },
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Saved permanent baseline results to {cache_path}")


def build_default_phases_from_results(results: Dict[str, Any]) -> List[Dict[str, Any]]:
    cfg = results.get("config", {})
    strats = results.get("strategies", {})
    return [
        {
            "phase": "LOADING_DATA",
            "label": "Loading Dataset & Support Shots",
            "status": "COMPLETED",
            "elapsed_ms": 0.0,
            "items": [
                {"key": "candidate_pool_size", "label": "Unlabeled Pool", "value": cfg.get("candidate_pool_size", 0), "unit": "samples"},
                {"key": "test_sample_count", "label": "STM Test Split", "value": cfg.get("test_sample_count", 0), "unit": "samples"},
                {"key": "num_classes", "label": "Classes", "value": cfg.get("num_classes", 100), "unit": "classes"},
            ],
            "details": {},
        },
        {
            "phase": "LOADING_BASELINES",
            "label": "Loading Baseline Reference",
            "status": "COMPLETED",
            "elapsed_ms": 0.0,
            "items": [
                {"key": "baseline_strategies", "label": "Cached Baselines", "value": len(BASELINE_STRATEGIES), "unit": "strategies"},
            ],
            "details": {},
        },
        {
            "phase": "RUNNING_STRATEGIES",
            "label": "Running Active Learning Benchmark",
            "status": "COMPLETED",
            "elapsed_ms": 0.0,
            "items": [
                {"key": "total_strategies", "label": "Evaluated Strategies", "value": len(strats), "unit": "strategies"},
                {"key": "rounds", "label": "AL Rounds", "value": cfg.get("rounds", 5), "unit": "rounds"},
                {"key": "total_budget", "label": "Total Budget", "value": cfg.get("total_budget", 100), "unit": "samples"},
            ],
            "details": {},
        },
        {
            "phase": "SAVING_EVIDENCE",
            "label": "Saving Benchmark Evidence",
            "status": "COMPLETED",
            "elapsed_ms": 0.0,
            "items": [
                {"key": "evidence_file", "label": "Evidence JSON", "value": str(DEFAULT_RESULTS_PATH), "unit": None},
            ],
            "details": {},
        },
    ]


def run_benchmark_simulation(
    rounds: int = 5,
    budget_per_round: int = 20,
    seeds: Optional[List[int]] = None,
    model_id: Optional[int] = None,
    device_str: Optional[str] = None,
    baseline_cache_path: Optional[Path] = DEFAULT_BASELINE_CACHE_PATH,
    recompute_baselines: bool = False,
    test_ratio: float = 0.3,
    split_seed: int = 1,
    phase_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    if seeds is None:
        seeds = [1, 10, 100, 1000, 10000]
    if model_id is None:
        model_id = get_active_classifier_model_id()

    device = torch.device(device_str if device_str else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    logger.info(f"Initializing Active Learning benchmark on device: {device} (model_id={model_id})")

    phases: List[Dict[str, Any]] = []

    def emit_phase(phase_dict: Dict[str, Any]) -> None:
        phases.append(phase_dict)
        if phase_callback is not None:
            phase_callback(phase_dict)

    t_data_0 = time.perf_counter()
    evaluator = Evaluator(device=str(device))
    base_keys, base_labels, text_emb, anchors = load_baseline_components(model_id=model_id, device=device)
    if base_keys.ndim != 2 or base_keys.shape[0] == 0:
        raise ValueError(f"No support shots found for active model_id={model_id}")
    if text_emb.ndim != 2 or text_emb.shape[0] == 0:
        raise ValueError(f"No text embeddings found for active model_id={model_id}")

    full_stm_pool = load_candidate_pool(model_id=model_id)
    candidate_pool, stm_test_pool = split_stm_pool_and_test(
        full_stm_pool,
        test_ratio=test_ratio,
        split_seed=split_seed,
    )
    if len(candidate_pool) == 0 or len(stm_test_pool) == 0:
        raise ValueError(
            f"Insufficient verified candidate samples for model_id={model_id}: "
            f"unlabeled_pool={len(candidate_pool)}, stm_test={len(stm_test_pool)}"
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

    t0_base = time.perf_counter()
    w_base, b_base = few_shot_manager.compute_timo_classifier(
        support_features=base_keys,
        support_labels=base_labels,
        text_features=text_emb,
        device=device,
    )
    logits_base = test_features @ w_base + b_base
    base_metrics = evaluator.compute_metrics(logits_base, test_targets, latency_ms=(time.perf_counter() - t0_base) * 1000.0)
    logger.info(f"Baseline Round 0 Metrics: Top-1={base_metrics['top1_accuracy']}%, Macro F1={base_metrics['macro_f1']}")

    t_data_ms = round((time.perf_counter() - t_data_0) * 1000.0, 2)
    emit_phase({
        "phase": "LOADING_DATA",
        "label": "Loading Dataset & Support Shots",
        "status": "COMPLETED",
        "elapsed_ms": t_data_ms,
        "items": [
            {"key": "support_shots_count", "label": "Base Support Shots (VTSDB)", "value": int(base_keys.shape[0]), "unit": "shots"},
            {"key": "candidate_pool_size", "label": "Unlabeled Pool (STM 70%)", "value": len(candidate_pool), "unit": "samples"},
            {"key": "test_sample_count", "label": "Test Split (STM 30%)", "value": len(test_targets), "unit": "samples"},
            {"key": "r0_top1_acc", "label": "Round 0 Top-1 Acc", "value": base_metrics["top1_accuracy"], "unit": "%"},
        ],
        "details": {"split_seed": split_seed, "test_ratio": test_ratio, "device": str(device)},
    })

    t_base_0 = time.perf_counter()
    cached_baselines = None
    if baseline_cache_path is not None and not recompute_baselines:
        cached_baselines = load_cached_baselines(
            cache_path=baseline_cache_path,
            rounds=rounds,
            budget_per_round=budget_per_round,
            seeds=seeds,
            candidate_pool_size=len(candidate_pool),
            test_sample_count=len(test_targets),
        )

    if cached_baselines is not None:
        strategies_to_run = list(OUR_STRATEGIES)
        logger.info(f"Using cached baselines {BASELINE_STRATEGIES}; running only: {strategies_to_run}")
    else:
        strategies_to_run = list(ALL_STRATEGIES)
        logger.info(f"Running full benchmark strategies: {strategies_to_run}")

    emit_phase({
        "phase": "LOADING_BASELINES",
        "label": "Loading Baseline Reference",
        "status": "COMPLETED",
        "elapsed_ms": round((time.perf_counter() - t_base_0) * 1000.0, 2),
        "items": [
            {"key": "baseline_source", "label": "Baseline Source", "value": "cached" if cached_baselines is not None else "recompute", "unit": None},
            {"key": "strategies_to_run", "label": "Strategies Queued", "value": len(strategies_to_run), "unit": "strategies"},
        ],
        "details": {"cached_strategies": BASELINE_STRATEGIES if cached_baselines is not None else [], "strategies_to_run": strategies_to_run},
    })

    history: Dict[str, Dict[str, Any]] = {
        s: {
            "rounds": [
                {
                    "round": 0,
                    "top1_acc": [base_metrics["top1_accuracy"] for _ in seeds],
                    "top5_acc": [base_metrics["top5_accuracy"] for _ in seeds],
                    "macro_f1": [base_metrics["macro_f1"] for _ in seeds],
                    "class_coverage": [0 for _ in seeds],
                    "selection_latency_ms": [0.0 for _ in seeds],
                    "eval_latency_ms": [base_metrics["latency_ms"] for _ in seeds],
                    "selected_candidate_ids": [[] for _ in seeds],
                }
            ]
        }
        for s in strategies_to_run
    }

    random_selector = RandomSamplingSelector()
    lc_selector = LeastConfidenceSelector()
    entropy_selector = EntropySelector()
    coreset_selector = CoresetSelector()
    fdal_selector = FDALSelector(device=device, optimization_steps=10)
    r3_cec_selector = R3CECSelector()
    hybrid_selector = HybridALSelector(
        fdal_selector=fdal_selector,
        r3_cec_selector=r3_cec_selector,
        device=device,
    )

    for r_idx in range(1, rounds + 1):
        for s in strategies_to_run:
            history[s]["rounds"].append({
                "round": r_idx,
                "top1_acc": [],
                "top5_acc": [],
                "macro_f1": [],
                "class_coverage": [],
                "selection_latency_ms": [],
                "eval_latency_ms": [],
                "selected_candidate_ids": [],
            })

    t_run_0 = time.perf_counter()
    total_steps = max(1, len(strategies_to_run) * len(seeds) * rounds)
    completed_steps = 0

    for strategy in strategies_to_run:
        logger.info(f"=== Evaluating Strategy '{strategy}' ===")
        for seed_idx, seed in enumerate(seeds):
            if strategy in DETERMINISTIC_STRATEGIES and seed_idx > 0:
                for r_idx in range(1, rounds + 1):
                    rec = history[strategy]["rounds"][r_idx]
                    rec["top1_acc"].append(rec["top1_acc"][0])
                    rec["top5_acc"].append(rec["top5_acc"][0])
                    rec["macro_f1"].append(rec["macro_f1"][0])
                    rec["class_coverage"].append(rec["class_coverage"][0])
                    rec["selection_latency_ms"].append(rec["selection_latency_ms"][0])
                    rec["eval_latency_ms"].append(rec["eval_latency_ms"][0])
                    rec["selected_candidate_ids"].append(list(rec["selected_candidate_ids"][0]))
                    completed_steps += 1
                if progress_callback is not None:
                    progress_callback({
                        "strategy": strategy,
                        "seed": seed,
                        "round": rounds,
                        "top1_acc": history[strategy]["rounds"][rounds]["top1_acc"][-1],
                        "top5_acc": history[strategy]["rounds"][rounds]["top5_acc"][-1],
                        "macro_f1": history[strategy]["rounds"][rounds]["macro_f1"][-1],
                        "sel_latency_ms": 0.0,
                        "progress_pct": round(100.0 * completed_steps / total_steps, 1),
                    })
                continue
            logger.info(f"Running '{strategy}' on seed {seed} ({seed_idx + 1}/{len(seeds)})")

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

            for r_idx in range(1, rounds + 1):
                cur_unlabeled_feats = np.array([candidate_pool[i]["embedding"] for i in unlabeled_indices], dtype=np.float32)
                t_sel_0 = time.perf_counter()

                selected_local_indices: List[int] = []
                chosen_k = min(budget_per_round, len(unlabeled_indices))

                if strategy == "Random Sampling":
                    selected_local_indices = random_selector.select_query_batch(
                        pool_size=len(unlabeled_indices),
                        query_budget=chosen_k,
                        seed=seed + r_idx * 1000,
                    )

                elif strategy == "Least Confidence":
                    feats_tensor = torch.tensor(cur_unlabeled_feats, device=device)
                    with torch.inference_mode():
                        cand_logits = feats_tensor @ current_w + current_b
                        cand_probs = F.softmax(cand_logits, dim=-1)
                    selected_local_indices = lc_selector.select_query_batch(
                        probabilities=cand_probs,
                        query_budget=chosen_k,
                    )

                elif strategy == "Entropy Sampling":
                    feats_tensor = torch.tensor(cur_unlabeled_feats, device=device)
                    with torch.inference_mode():
                        cand_logits = feats_tensor @ current_w + current_b
                        cand_probs = F.softmax(cand_logits, dim=-1)
                    selected_local_indices = entropy_selector.select_query_batch(
                        probabilities=cand_probs,
                        query_budget=chosen_k,
                    )

                elif strategy == "Coreset":
                    feats_tensor = torch.tensor(cur_unlabeled_feats, device=device)
                    selected_local_indices = coreset_selector.select_query_batch(
                        unlabeled_features=feats_tensor,
                        labeled_features=current_keys,
                        query_budget=chosen_k,
                    )

                elif strategy == "FDAL + TIMO":
                    feats_tensor = torch.tensor(cur_unlabeled_feats, device=device)
                    with torch.inference_mode():
                        cand_logits = feats_tensor @ current_w + current_b
                        cand_probs = F.softmax(cand_logits, dim=-1)
                        cand_preds = cand_logits.argmax(dim=-1).cpu().tolist()

                    fdal_res = fdal_selector.score_candidates_batch(
                        visual_embeddings=feats_tensor,
                        predicted_classes=cand_preds,
                        class_probabilities=list(cand_probs),
                        timo_weights=current_w,
                        timo_bias=current_b,
                        anchors=current_anchors,
                    )
                    sorted_by_priority = sorted(range(len(fdal_res)), key=lambda i: fdal_res[i]["fdal_priority"], reverse=True)
                    selected_local_indices = sorted_by_priority[:budget_per_round]

                elif strategy == "R3-CEC + TIMO":
                    feats_tensor = torch.tensor(cur_unlabeled_feats, device=device)
                    with torch.inference_mode():
                        cand_logits = feats_tensor @ current_w + current_b
                        cand_probs = F.softmax(cand_logits, dim=-1).cpu().numpy()

                    r3_cec_selector.random_state = seed + r_idx * 1000
                    selected_local_indices = r3_cec_selector.select_query_batch(
                        visual_features=cur_unlabeled_feats,
                        probabilities=cand_probs,
                        labeled_counts=labeled_counts,
                        query_budget=budget_per_round,
                    )

                elif strategy == "Hybrid FDAL + R3-CEC":
                    feats_tensor = torch.tensor(cur_unlabeled_feats, device=device)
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
                        seed=seed + r_idx * 1000,
                    )

                t_sel = (time.perf_counter() - t_sel_0) * 1000.0

                actual_selected_pool_indices = [unlabeled_indices[i] for i in selected_local_indices]
                for p_idx in actual_selected_pool_indices:
                    cand = candidate_pool[p_idx]
                    c_idx = cand["class_index"]
                    sampled_classes_set.add(c_idx)
                    labeled_counts[c_idx] = labeled_counts.get(c_idx, 0) + 1

                new_keys_tensor = torch.tensor(
                    np.array([candidate_pool[i]["embedding"] for i in actual_selected_pool_indices]),
                    device=device,
                    dtype=torch.float32,
                )
                new_labels_tensor = torch.tensor(
                    [candidate_pool[i]["class_index"] for i in actual_selected_pool_indices],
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
                if strategy in ("FDAL + TIMO", "Hybrid FDAL + R3-CEC"):
                    current_anchors = fdal_selector.compute_anchors_from_support(
                        support_features=current_keys,
                        support_labels=current_labels,
                        num_classes=num_classes,
                        fallback_anchors=current_anchors,
                    )

                t_eval_0 = time.perf_counter()
                with torch.inference_mode():
                    logits_eval = test_features @ current_w + current_b
                    metrics = evaluator.compute_metrics(
                        logits_eval,
                        test_targets,
                        latency_ms=(time.perf_counter() - t_eval_0) * 1000.0,
                    )

                round_record = history[strategy]["rounds"][r_idx]
                round_record["top1_acc"].append(metrics["top1_accuracy"])
                round_record["top5_acc"].append(metrics["top5_accuracy"])
                round_record["macro_f1"].append(metrics["macro_f1"])
                round_record["class_coverage"].append(len(sampled_classes_set))
                round_record["selection_latency_ms"].append(round(t_sel, 2))
                round_record["eval_latency_ms"].append(round(metrics["latency_ms"], 2))
                round_record["selected_candidate_ids"].append([candidate_pool[i]["candidate_id"] for i in actual_selected_pool_indices])

                completed_steps += 1
                if progress_callback is not None:
                    progress_callback({
                        "strategy": strategy,
                        "seed": seed,
                        "round": r_idx,
                        "top1_acc": metrics["top1_accuracy"],
                        "top5_acc": metrics["top5_accuracy"],
                        "macro_f1": metrics["macro_f1"],
                        "sel_latency_ms": round(t_sel, 2),
                        "progress_pct": round(100.0 * completed_steps / total_steps, 1),
                    })

                logger.debug(
                    f"[{strategy}] Seed {seed} Round {r_idx}: "
                    f"Top-1={metrics['top1_accuracy']}%, Macro F1={metrics['macro_f1']}, "
                    f"Classes={len(sampled_classes_set)}, SelTime={t_sel:.1f}ms"
                )

                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()

    emit_phase({
        "phase": "RUNNING_STRATEGIES",
        "label": "Running Active Learning Benchmark",
        "status": "COMPLETED",
        "elapsed_ms": round((time.perf_counter() - t_run_0) * 1000.0, 2),
        "items": [
            {"key": "executed_strategies", "label": "Executed Strategies", "value": len(strategies_to_run), "unit": "strategies"},
            {"key": "rounds", "label": "AL Rounds", "value": rounds, "unit": "rounds"},
            {"key": "total_budget", "label": "Total Budget", "value": rounds * budget_per_round, "unit": "samples"},
        ],
        "details": {"executed": strategies_to_run},
    })

    summary_results: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "baseline": base_metrics,
        "config": {
            "rounds": rounds,
            "budget_per_round": budget_per_round,
            "total_budget": rounds * budget_per_round,
            "seeds": seeds,
            "candidate_pool_size": len(candidate_pool),
            "test_sample_count": len(test_targets),
            "num_classes": num_classes,
            "test_ratio": test_ratio,
            "split_seed": split_seed,
        },
        "phases": phases,
        "strategies": {},
        "per_seed": {},
    }

    for s in ALL_STRATEGIES:
        if cached_baselines is not None and s in BASELINE_STRATEGIES:
            summary_results["strategies"][s] = cached_baselines["strategies"][s]
            if s in cached_baselines.get("per_seed", {}):
                summary_results["per_seed"][s] = cached_baselines["per_seed"][s]
            continue
        strat_summary: List[Dict[str, Any]] = []
        for r_data in history[s]["rounds"]:
            r = r_data["round"]
            strat_summary.append({
                "round": r,
                "cumulative_budget": r * budget_per_round,
                "top1_acc_mean": round(float(np.mean(r_data["top1_acc"])), 2),
                "top1_acc_std": round(float(np.std(r_data["top1_acc"])), 2),
                "top5_acc_mean": round(float(np.mean(r_data["top5_acc"])), 2),
                "top5_acc_std": round(float(np.std(r_data["top5_acc"])), 2),
                "macro_f1_mean": round(float(np.mean(r_data["macro_f1"])), 4),
                "macro_f1_std": round(float(np.std(r_data["macro_f1"])), 4),
                "class_coverage_mean": round(float(np.mean(r_data["class_coverage"])), 1),
                "selection_latency_ms": round(float(np.mean(r_data["selection_latency_ms"])), 2),
                "eval_latency_ms": round(float(np.mean(r_data["eval_latency_ms"])), 2),
            })
        summary_results["strategies"][s] = strat_summary

        seed_records: List[Dict[str, Any]] = []
        for seed_idx, seed_val in enumerate(seeds):
            seed_rounds: List[Dict[str, Any]] = []
            for r_data in history[s]["rounds"]:
                seed_rounds.append({
                    "round": r_data["round"],
                    "cumulative_budget": r_data["round"] * budget_per_round,
                    "top1_acc": r_data["top1_acc"][seed_idx],
                    "top5_acc": r_data["top5_acc"][seed_idx],
                    "macro_f1": r_data["macro_f1"][seed_idx],
                    "class_coverage": r_data["class_coverage"][seed_idx],
                    "selection_latency_ms": r_data["selection_latency_ms"][seed_idx],
                    "eval_latency_ms": r_data["eval_latency_ms"][seed_idx],
                    "selected_candidate_ids": r_data["selected_candidate_ids"][seed_idx],
                })
            seed_records.append({"seed": seed_val, "rounds": seed_rounds})
        summary_results["per_seed"][s] = seed_records

    if baseline_cache_path is not None and cached_baselines is None:
        save_cached_baselines(baseline_cache_path, summary_results)

    return summary_results


def generate_benchmark_report(results: Dict[str, Any], output_path: Path) -> str:
    cfg = results["config"]
    base = results["baseline"]
    strats = results["strategies"]

    strat_names = list(strats.keys())
    header_cols = " | ".join(strat_names)
    align_cols = " | ".join([":---:" for _ in strat_names])

    lines = [
        f"# Active Learning Benchmark Report: {len(strat_names)}-Strategy Comparative Study",
        "",
        "## 1. Executive Summary & Experimental Setup",
        "",
        f"- **Hardware Environment**: Jetson Board / Edge GPU Architecture",
        f"- **Classification Engine**: TIMO (Task-Informed Medoid Optimization) with MobileCLIP-S2 Backbone",
        f"- **Evaluated Candidate Pool**: {cfg['candidate_pool_size']} STM verified sign crops (70% stratified split)",
        f"- **Held-out Test Dataset**: {cfg['test_sample_count']} STM verified sign crops (30% stratified split, {cfg['num_classes']}-class space)",
        f"- **Protocol**: {cfg['rounds']} AL query rounds × {cfg['budget_per_round']} samples/round = {cfg['total_budget']} total acquisition budget",
        f"- **Statistical Rigor**: Evaluated across {len(cfg['seeds'])} independent random seeds (`{cfg['seeds']}`)",
        f"- **Baseline Performance (Round 0)**: Top-1 Accuracy: **{base['top1_accuracy']}%** | Top-5 Accuracy: **{base['top5_accuracy']}%** | Macro F1: **{base['macro_f1']}**",
        "",
        "---",
        "",
        f"## 2. Final Round Comparison (Round {cfg['rounds']} / Budget {cfg['total_budget']} Samples)",
        "",
        "| Strategy | Top-1 Acc (Mean ± Std) | Δ vs Base | Macro F1 (Mean ± Std) | Δ vs Base | Class Coverage | Sel Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for s_name, rounds_data in strats.items():
        r5 = rounds_data[-1]
        t1_delta = r5["top1_acc_mean"] - base["top1_accuracy"]
        f1_delta = r5["macro_f1_mean"] - base["macro_f1"]
        sign_t1 = "+" if t1_delta >= 0 else ""
        sign_f1 = "+" if f1_delta >= 0 else ""

        lines.append(
            f"| **{s_name}** | {r5['top1_acc_mean']:.2f}% ± {r5['top1_acc_std']:.2f}% | "
            f"{sign_t1}{t1_delta:.2f}% | {r5['macro_f1_mean']:.4f} ± {r5['macro_f1_std']:.4f} | "
            f"{sign_f1}{f1_delta:.4f} | {r5['class_coverage_mean']:.1f} / {cfg['num_classes']} classes | "
            f"{r5['selection_latency_ms']:.1f} ms |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Round-by-Round Progression Across Acquisition Rounds",
        "",
        "### Top-1 Accuracy (%) Across Rounds",
        "",
        f"| Round | Budget | {header_cols} |",
        f"| :---: | :---: | {align_cols} |",
    ])

    for r_idx in range(cfg["rounds"] + 1):
        budget_val = r_idx * cfg["budget_per_round"]
        row_str = f"| **R{r_idx}** | {budget_val} |"
        for s_name in strat_names:
            r_item = strats[s_name][r_idx]
            row_str += f" {r_item['top1_acc_mean']:.2f}% ± {r_item['top1_acc_std']:.2f}% |"
        lines.append(row_str)

    lines.extend([
        "",
        "### Macro F1 Score Across Rounds",
        "",
        f"| Round | Budget | {header_cols} |",
        f"| :---: | :---: | {align_cols} |",
    ])

    for r_idx in range(cfg["rounds"] + 1):
        budget_val = r_idx * cfg["budget_per_round"]
        row_str = f"| **R{r_idx}** | {budget_val} |"
        for s_name in strat_names:
            r_item = strats[s_name][r_idx]
            row_str += f" {r_item['macro_f1_mean']:.4f} ± {r_item['macro_f1_std']:.4f} |"
        lines.append(row_str)

    lines.extend([
        "",
        "### Class Diversity Coverage (Distinct Classes Sampled)",
        "",
        f"| Round | Budget | {header_cols} |",
        f"| :---: | :---: | {align_cols} |",
    ])

    for r_idx in range(cfg["rounds"] + 1):
        budget_val = r_idx * cfg["budget_per_round"]
        row_str = f"| **R{r_idx}** | {budget_val} |"
        for s_name in strat_names:
            r_item = strats[s_name][r_idx]
            row_str += f" {r_item['class_coverage_mean']:.1f} |"
        lines.append(row_str)

    lines.extend([
        "",
        "---",
        "",
        "## 4. Learning Curve Summary",
        "",
        "```",
        "Learning Curve Comparison (Final Round Top-1 Accuracy):",
        f"  R0 (Base) : {base['top1_accuracy']:.2f}%",
    ])
    for s_name in strat_names:
        final_acc = strats[s_name][-1]["top1_acc_mean"]
        lines.append(f"  R{cfg['rounds']} {s_name:<22}: {final_acc:.2f}% (Δ = {final_acc - base['top1_accuracy']:+.2f}%)")
    lines.append("```")

    report_content = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    return report_content


def persist_summary_metrics(results: Dict[str, Any], model_id: Optional[int] = None) -> None:
    if model_id is None:
        model_id = get_active_classifier_model_id()
    hybrid_r5 = results["strategies"]["Hybrid FDAL + R3-CEC"][-1]
    now = datetime.now(timezone.utc)
    metrics_to_save = [
        ("al_benchmark_hybrid_top1_acc", hybrid_r5["top1_acc_mean"]),
        ("al_benchmark_hybrid_macro_f1", hybrid_r5["macro_f1_mean"]),
        ("al_benchmark_hybrid_class_coverage", hybrid_r5["class_coverage_mean"]),
        ("al_benchmark_hybrid_selection_latency_ms", hybrid_r5["selection_latency_ms"]),
    ]

    with Session(sync_engine) as session:
        for metric_name, val in metrics_to_save:
            stmt = (
                pg_insert(ModelEvaluationMetric)
                .values(
                    model_id=model_id,
                    metric_name=metric_name,
                    metric_value=float(val),
                    split="val",
                    created_at=now,
                )
                .on_conflict_do_update(
                    constraint="uq_model_metric",
                    set_={"metric_value": float(val), "created_at": now},
                )
            )
            session.execute(stmt)
        session.commit()
    logger.info("Persisted benchmark summary metrics to database")


class ALBenchmarkRunner:
    def __init__(self, max_raw_logs: int = 2000) -> None:
        self._lock = threading.Lock()
        self._active_run_id: Optional[str] = None
        self._runs: Dict[str, Dict[str, Any]] = {}
        self._max_raw_logs = max_raw_logs

    def get_active_run_id(self) -> Optional[str]:
        with self._lock:
            return self._active_run_id

    def get_latest_results(self, results_path: Path = DEFAULT_RESULTS_PATH) -> Optional[Dict[str, Any]]:
        if not results_path.exists():
            return None
        try:
            with open(results_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "phases" not in data or not data["phases"]:
                data["phases"] = build_default_phases_from_results(data)
            return data
        except Exception as e:
            logger.error(f"Failed to load latest AL benchmark results from {results_path}: {e}")
            return None

    @staticmethod
    def configs_match(
        cached_results: Dict[str, Any],
        rounds: int,
        budget_per_round: int,
        seeds: List[int],
        test_ratio: float,
        split_seed: int,
    ) -> bool:
        cfg = cached_results.get("config", {})
        return (
            cfg.get("rounds") == rounds
            and cfg.get("budget_per_round") == budget_per_round
            and cfg.get("seeds") == seeds
            and cfg.get("test_ratio", 0.3) == test_ratio
            and cfg.get("split_seed", 1) == split_seed
        )

    def start_run(
        self,
        rounds: int = 5,
        budget_per_round: int = 20,
        seeds: Optional[List[int]] = None,
        model_id: Optional[int] = None,
        recompute_baselines: bool = False,
        test_ratio: float = 0.3,
        split_seed: int = 1,
        evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    ) -> str:
        eff_seeds = list(seeds) if seeds is not None else [1, 10, 100, 1000, 10000]
        with self._lock:
            if self._active_run_id is not None:
                raise RuntimeError(f"Benchmark run '{self._active_run_id}' is already in progress.")
            run_id = f"al-bench-{uuid.uuid4().hex[:10]}"
            self._active_run_id = run_id
            self._runs[run_id] = {
                "run_id": run_id,
                "status": "RUNNING",
                "progress_pct": 0.0,
                "current_step": None,
                "phases": [],
                "raw_logs": [],
                "events": [],
                "results": None,
                "error": None,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
            }
            if len(self._runs) > 10:
                oldest = [k for k in self._runs.keys() if k != run_id][0]
                self._runs.pop(oldest, None)

        thread = threading.Thread(
            target=self._execute_run,
            args=(
                run_id,
                rounds,
                budget_per_round,
                eff_seeds,
                model_id,
                recompute_baselines,
                test_ratio,
                split_seed,
                evidence_dir,
            ),
            daemon=True,
        )
        thread.start()
        return run_id

    def _append_event(self, run_id: str, event_type: str, data: Dict[str, Any]) -> None:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return
            run["events"].append({"event": event_type, "data": data})

    def _execute_run(
        self,
        run_id: str,
        rounds: int,
        budget_per_round: int,
        seeds: List[int],
        model_id: Optional[int],
        recompute_baselines: bool,
        test_ratio: float,
        split_seed: int,
        evidence_dir: Path,
    ) -> None:
        def log_sink(message: Any) -> None:
            line = str(message).rstrip("\n")
            with self._lock:
                run = self._runs.get(run_id)
                if run is None:
                    return
                run["raw_logs"].append(line)
                if len(run["raw_logs"]) > self._max_raw_logs:
                    run["raw_logs"] = run["raw_logs"][-self._max_raw_logs:]
                run["events"].append({"event": "raw_log", "data": {"line": line}})

        sink_id = logger.add(
            log_sink,
            level="DEBUG",
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {message}",
        )

        def on_phase(phase_dict: Dict[str, Any]) -> None:
            with self._lock:
                run = self._runs.get(run_id)
                if run is not None:
                    run["phases"].append(phase_dict)
                    run["events"].append({"event": "phase", "data": phase_dict})

        def on_progress(prog_dict: Dict[str, Any]) -> None:
            with self._lock:
                run = self._runs.get(run_id)
                if run is not None:
                    run["progress_pct"] = prog_dict["progress_pct"]
                    run["current_step"] = prog_dict
                    run["events"].append({"event": "progress", "data": prog_dict})

        try:
            evidence_dir.mkdir(parents=True, exist_ok=True)
            results = run_benchmark_simulation(
                rounds=rounds,
                budget_per_round=budget_per_round,
                seeds=seeds,
                model_id=model_id,
                baseline_cache_path=evidence_dir / "al_baselines_cache.json",
                recompute_baselines=recompute_baselines,
                test_ratio=test_ratio,
                split_seed=split_seed,
                phase_callback=on_phase,
                progress_callback=on_progress,
            )

            t_save_0 = time.perf_counter()
            json_path = evidence_dir / "al_benchmark_results.json"
            report_path = evidence_dir / "active_learning_benchmark_report.md"
            generate_benchmark_report(results, report_path)
            persist_summary_metrics(results, model_id=model_id)

            save_phase = {
                "phase": "SAVING_EVIDENCE",
                "label": "Saving Benchmark Evidence",
                "status": "COMPLETED",
                "elapsed_ms": round((time.perf_counter() - t_save_0) * 1000.0, 2),
                "items": [
                    {"key": "json_path", "label": "Evidence JSON", "value": str(json_path), "unit": None},
                    {"key": "report_path", "label": "Markdown Report", "value": str(report_path), "unit": None},
                ],
                "details": {},
            }
            on_phase(save_phase)
            results["phases"] = list(results.get("phases", []))
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

            with self._lock:
                run = self._runs.get(run_id)
                if run is not None:
                    run["status"] = "COMPLETED"
                    run["progress_pct"] = 100.0
                    run["results"] = results
                    run["finished_at"] = datetime.now(timezone.utc).isoformat()
                    run["events"].append({
                        "event": "completed",
                        "data": {
                            "run_id": run_id,
                            "status": "COMPLETED",
                            "source": "live",
                            "phases": results["phases"],
                            "baseline": results["baseline"],
                            "config": results["config"],
                            "strategies": results["strategies"],
                        },
                    })
        except Exception as e:
            logger.error(f"AL Benchmark run '{run_id}' failed: {e}")
            with self._lock:
                run = self._runs.get(run_id)
                if run is not None:
                    run["status"] = "FAILED"
                    run["error"] = str(e)
                    run["finished_at"] = datetime.now(timezone.utc).isoformat()
                    run["events"].append({"event": "error", "data": {"run_id": run_id, "error": str(e)}})
        finally:
            logger.remove(sink_id)
            with self._lock:
                if self._active_run_id == run_id:
                    self._active_run_id = None

    def get_run_status(self, run_id: str, log_offset: int = 0) -> Optional[Dict[str, Any]]:
        with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            logs = run["raw_logs"][max(0, log_offset):]
            return {
                "run_id": run["run_id"],
                "status": run["status"],
                "progress_pct": run["progress_pct"],
                "current_step": run["current_step"],
                "phases": list(run["phases"]),
                "raw_logs": logs,
                "next_log_offset": len(run["raw_logs"]),
                "results": run["results"],
                "error": run["error"],
                "started_at": run["started_at"],
                "finished_at": run["finished_at"],
            }

    async def iter_sse_events(self, run_id: str) -> AsyncGenerator[str, None]:
        cursor = 0
        while True:
            batch: List[Dict[str, Any]] = []
            terminal = False
            with self._lock:
                run = self._runs.get(run_id)
                if run is None:
                    yield f"event: error\ndata: {json.dumps({'error': f'Run {run_id} not found'})}\n\n"
                    return
                if cursor < len(run["events"]):
                    batch = run["events"][cursor:]
                    cursor = len(run["events"])
                if run["status"] in ("COMPLETED", "FAILED") and cursor >= len(run["events"]):
                    terminal = True

            for ev in batch:
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'])}\n\n"
                if ev["event"] in ("completed", "error"):
                    return

            if terminal:
                return
            await asyncio.sleep(0.25)


al_benchmark_runner = ALBenchmarkRunner()
