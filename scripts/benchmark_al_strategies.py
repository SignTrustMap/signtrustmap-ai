import argparse
import json
from pathlib import Path
from loguru import logger

from src.core.active_learning.benchmark_runner import (
    DEFAULT_BASELINE_CACHE_PATH,
    DEFAULT_EVIDENCE_DIR,
    generate_benchmark_report,
    persist_summary_metrics,
    run_benchmark_simulation,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--test-ratio", type=float, default=0.3)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 10, 100, 1000, 10000])
    parser.add_argument("--model-id", type=int, default=2)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_EVIDENCE_DIR))
    parser.add_argument("--baseline-cache", type=str, default=str(DEFAULT_BASELINE_CACHE_PATH))
    parser.add_argument("--recompute-baselines", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = run_benchmark_simulation(
        rounds=args.rounds,
        budget_per_round=args.budget,
        seeds=args.seeds,
        model_id=args.model_id,
        device_str=args.device,
        baseline_cache_path=Path(args.baseline_cache),
        recompute_baselines=bool(args.recompute_baselines),
        test_ratio=args.test_ratio,
        split_seed=args.split_seed,
    )

    json_path = out_dir / "al_benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved benchmark raw results to {json_path}")

    report_path = out_dir / "active_learning_benchmark_report.md"
    generate_benchmark_report(results, report_path)
    logger.info(f"Generated benchmark report at {report_path}")

    persist_summary_metrics(results, model_id=args.model_id)


if __name__ == "__main__":
    main()
