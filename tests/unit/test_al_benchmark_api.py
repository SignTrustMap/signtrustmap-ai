import json
from pathlib import Path
import time
from unittest.mock import patch
from fastapi.testclient import TestClient
from loguru import logger

from main import app
from src.core.active_learning.benchmark_runner import al_benchmark_runner


def test_al_benchmark_get_and_post_cached():
    with TestClient(app) as client:
        res_get = client.get("/api/v1/active-learning/benchmark")
        assert res_get.status_code == 200
        data = res_get.json()
        assert data["status"] == "COMPLETED"
        assert data["source"] == "cached"
        assert len(data["phases"]) >= 1
        assert "Hybrid FDAL + R3-CEC" in data["strategies"]

        res_post = client.post("/api/v1/active-learning/benchmark", json={"force": False})
        assert res_post.status_code == 200
        post_data = res_post.json()
        assert post_data["source"] == "cached"
        assert post_data["status"] == "COMPLETED"
        assert len(post_data["strategies"]) == 7

        res_post_mismatch = client.post(
            "/api/v1/active-learning/benchmark",
            json={"force": False, "split_seed": 999, "rounds": 7},
        )
        assert res_post_mismatch.status_code == 200
        mismatch_data = res_post_mismatch.json()
        assert mismatch_data["source"] == "cached"
        assert mismatch_data["status"] == "COMPLETED"


def test_al_benchmark_force_live_progress_sse_and_conflict(tmp_path: Path):
    def fake_sim(**kwargs):
        phase_cb = kwargs.get("phase_callback")
        prog_cb = kwargs.get("progress_callback")
        logger.info("Simulated benchmark log line 1")
        if phase_cb:
            phase_cb({
                "phase": "LOADING_DATA",
                "label": "Loading Dataset",
                "status": "COMPLETED",
                "elapsed_ms": 1.0,
                "items": [],
                "details": {},
            })
        time.sleep(0.15)
        if prog_cb:
            prog_cb({
                "strategy": "Hybrid FDAL + R3-CEC",
                "seed": 1,
                "round": 1,
                "top1_acc": 42.62,
                "top5_acc": 60.19,
                "macro_f1": 0.1132,
                "sel_latency_ms": 10.0,
                "progress_pct": 100.0,
            })
        return {
            "generated_at": "2026-11-28T06:00:00+00:00",
            "baseline": {"top1_accuracy": 38.32, "top5_accuracy": 49.53, "macro_f1": 0.1101, "latency_ms": 1.0},
            "config": {
                "rounds": 1,
                "budget_per_round": 20,
                "total_budget": 20,
                "seeds": [1],
                "candidate_pool_size": 244,
                "test_sample_count": 107,
                "num_classes": 100,
                "test_ratio": 0.3,
                "split_seed": 42,
            },
            "phases": [
                {
                    "phase": "LOADING_DATA",
                    "label": "Loading Dataset",
                    "status": "COMPLETED",
                    "elapsed_ms": 1.0,
                    "items": [],
                    "details": {},
                }
            ],
            "strategies": {
                "Hybrid FDAL + R3-CEC": [
                    {
                        "round": 0,
                        "cumulative_budget": 0,
                        "top1_acc_mean": 38.32,
                        "top1_acc_std": 0.0,
                        "top5_acc_mean": 49.53,
                        "top5_acc_std": 0.0,
                        "macro_f1_mean": 0.1101,
                        "macro_f1_std": 0.0,
                        "class_coverage_mean": 0.0,
                        "selection_latency_ms": 0.0,
                        "eval_latency_ms": 1.0,
                    }
                ]
            },
        }

    orig_start = al_benchmark_runner.start_run

    def start_run_tmp(**kwargs):
        kwargs["evidence_dir"] = tmp_path
        return orig_start(**kwargs)

    with patch("src.core.active_learning.benchmark_runner.run_benchmark_simulation", side_effect=fake_sim), \
         patch("src.core.active_learning.benchmark_runner.persist_summary_metrics"), \
         patch("src.core.active_learning.benchmark_runner.generate_benchmark_report"), \
         patch.object(al_benchmark_runner, "start_run", side_effect=start_run_tmp):
        with TestClient(app) as client:
            res = client.post("/api/v1/active-learning/benchmark", json={"force": True, "rounds": 1, "seeds": [1]})
            assert res.status_code == 202
            body = res.json()
            assert body["status"] == "RUNNING"
            assert body["source"] == "live"
            run_id = body["run_id"]

            res_dup = client.post("/api/v1/active-learning/benchmark", json={"force": True, "rounds": 1, "seeds": [1]})
            assert res_dup.status_code == 409

            with client.stream("GET", f"/api/v1/active-learning/benchmark/runs/{run_id}/stream") as sse:
                assert sse.status_code == 200
                text_body = "".join(sse.iter_text())
                assert "event: phase" in text_body
                assert "event: progress" in text_body
                assert "event: raw_log" in text_body
                assert "event: completed" in text_body

            res_status = client.get(f"/api/v1/active-learning/benchmark/runs/{run_id}?log_offset=0")
            assert res_status.status_code == 200
            st = res_status.json()
            assert st["status"] == "COMPLETED"
            assert st["progress_pct"] == 100.0
            assert len(st["raw_logs"]) >= 1
            assert any("Simulated benchmark log line 1" in line for line in st["raw_logs"])
            assert st["results"] is not None
