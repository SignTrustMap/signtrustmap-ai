from typing import Optional
from fastapi import APIRouter, Header, HTTPException, Query, status
from fastapi.responses import JSONResponse, StreamingResponse
from loguru import logger

from src.core.config import settings
from src.core.model_manager import model_manager
from src.core.few_shot_manager import few_shot_manager
from src.core.active_learning.detection_scorer import al_engine
from src.core.active_learning.feedback_processor import feedback_processor
from src.core.active_learning.benchmark_runner import al_benchmark_runner
from src.api.schemas.active_learning import (
    ALBenchmarkResponse,
    ALBenchmarkRunRequest,
    ALBenchmarkRunStatusResponse,
    SingleDetectionScoreRequest,
    SingleDetectionScoreResponse,
    StrategyInfoResponse,
    ALFeedbackRequest,
    ALFeedbackResponse,
)

router = APIRouter(tags=["Active Learning"])


@router.post("/detection/score", response_model=SingleDetectionScoreResponse)
async def score_single_detection(request: SingleDetectionScoreRequest):
    effective_name = request.s3_key or request.object_name
    logger.info(f"Received single detection scoring request for '{effective_name}'")
    try:
        return al_engine.score_single(
            object_name=effective_name,
            strategy=request.strategy,
            aggregation_method=request.aggregation_method,
            conf_threshold=request.conf_threshold,
        )
    except FileNotFoundError as e:
        logger.warning(f"Image not found on MinIO: {e}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
    except Exception as e:
        logger.error(f"Single detection scoring failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Scoring failed: {str(e)}",
        )


@router.get("/strategies", response_model=StrategyInfoResponse)
async def get_supported_strategies():
    logger.debug("Retrieving supported Active Learning strategies and aggregation methods.")
    return al_engine.get_supported_strategies()


@router.post("/feedback", response_model=ALFeedbackResponse)
async def ingest_active_learning_feedback(request: ALFeedbackRequest):
    logger.info(f"Received AL feedback batch with {len(request.items)} item(s)")
    if not request.items:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Feedback items list must not be empty.",
        )
    try:
        items_raw = [item.model_dump() for item in request.items]
        return feedback_processor.process_feedback_batch(
            items=items_raw,
            auto_trigger=request.auto_trigger,
        )
    except Exception as e:
        logger.error(f"Failed to process Active Learning feedback: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Feedback processing failed: {str(e)}",
        )


@router.post("/classifier/rebuild")
@router.post("/prototypes/rebuild")
async def rebuild_classifier_weights(
    weights_path: Optional[str] = None,
    internal_token: Optional[str] = Header(None, alias="X-Internal-Token"),
):
    if internal_token and internal_token != settings.INTERNAL_API_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid internal authorization token",
        )
    try:
        classifier = model_manager.get_classifier(weights_path)
        if classifier is None:
            raise RuntimeError("Classifier model is not loaded or configured.")

        timo_weights, timo_bias = few_shot_manager.build_timo_classifier(
            model_id=None,
            save_cache=True,
        )
        classifier.hot_reload_timo(timo_weights, timo_bias)
        num_classes = timo_bias.shape[0] if timo_bias is not None else 0
        feature_dim = timo_weights.shape[0] if timo_weights is not None else 0
        return {
            "status": "SUCCESS",
            "message": "TIMO classifier weights successfully rebuilt and hot-reloaded into memory",
            "classes_count": num_classes,
            "feature_dim": feature_dim,
            "device": str(classifier.device),
        }
    except Exception as e:
        logger.error(f"TIMO classifier rebuild failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"TIMO classifier rebuild failed: {str(e)}",
        )


@router.get("/benchmark", response_model=ALBenchmarkResponse)
async def get_latest_al_benchmark():
    latest = al_benchmark_runner.get_latest_results()
    active_run_id = al_benchmark_runner.get_active_run_id()
    if latest is None:
        return ALBenchmarkResponse(
            status="RUNNING" if active_run_id else "NOT_RUN",
            source="cached",
            active_run_id=active_run_id,
            stream_url=f"/api/v1/active-learning/benchmark/runs/{active_run_id}/stream" if active_run_id else None,
            status_url=f"/api/v1/active-learning/benchmark/runs/{active_run_id}" if active_run_id else None,
        )
    return ALBenchmarkResponse(
        status="COMPLETED",
        source="cached",
        active_run_id=active_run_id,
        generated_at=latest.get("generated_at"),
        phases=latest.get("phases", []),
        baseline=latest.get("baseline"),
        config=latest.get("config"),
        strategies=latest.get("strategies", {}),
    )


@router.post("/benchmark", response_model=ALBenchmarkResponse)
async def run_or_load_al_benchmark(request: ALBenchmarkRunRequest):
    if not request.force:
        latest = al_benchmark_runner.get_latest_results()
        if latest is not None and al_benchmark_runner.configs_match(
            latest,
            rounds=request.rounds,
            budget_per_round=request.budget_per_round,
            seeds=request.seeds,
            test_ratio=request.test_ratio,
            split_seed=request.split_seed,
        ):
            return ALBenchmarkResponse(
                status="COMPLETED",
                source="cached",
                active_run_id=al_benchmark_runner.get_active_run_id(),
                generated_at=latest.get("generated_at"),
                phases=latest.get("phases", []),
                baseline=latest.get("baseline"),
                config=latest.get("config"),
                strategies=latest.get("strategies", {}),
            )

    try:
        run_id = al_benchmark_runner.start_run(
            rounds=request.rounds,
            budget_per_round=request.budget_per_round,
            seeds=request.seeds,
            recompute_baselines=request.recompute_baselines,
            test_ratio=request.test_ratio,
            split_seed=request.split_seed,
        )
    except RuntimeError as e:
        active_id = al_benchmark_runner.get_active_run_id()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": str(e),
                "active_run_id": active_id,
                "stream_url": f"/api/v1/active-learning/benchmark/runs/{active_id}/stream" if active_id else None,
                "status_url": f"/api/v1/active-learning/benchmark/runs/{active_id}" if active_id else None,
            },
        )

    payload = ALBenchmarkResponse(
        status="RUNNING",
        source="live",
        run_id=run_id,
        active_run_id=run_id,
        stream_url=f"/api/v1/active-learning/benchmark/runs/{run_id}/stream",
        status_url=f"/api/v1/active-learning/benchmark/runs/{run_id}",
    )
    return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=payload.model_dump())


@router.get("/benchmark/runs/{run_id}", response_model=ALBenchmarkRunStatusResponse)
async def get_al_benchmark_run_status(
    run_id: str,
    log_offset: int = Query(0, ge=0, description="Return raw log lines starting from this index"),
):
    run_state = al_benchmark_runner.get_run_status(run_id=run_id, log_offset=log_offset)
    if run_state is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark run '{run_id}' not found",
        )
    return ALBenchmarkRunStatusResponse(**run_state)


@router.get("/benchmark/runs/{run_id}/stream")
async def stream_al_benchmark_run(run_id: str):
    if al_benchmark_runner.get_run_status(run_id=run_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Benchmark run '{run_id}' not found",
        )
    return StreamingResponse(
        al_benchmark_runner.iter_sse_events(run_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

