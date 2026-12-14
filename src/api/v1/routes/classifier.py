from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas.models import (
    ClassifierEvaluationBreakdownResponse,
    ClassifierEvaluationSamplesResponse,
    ClassifierRebuildRequest,
    ClassifierRebuildResponse,
    ClassifierSupportDiffResponse,
    ModelDeleteResponse,
    ModelDeployResponse,
    ModelEvaluationResponse,
    ModelMetricItem,
    ModelRollbackResponse,
    ModelSwitchResponse,
    ModelVersionItem,
)
from src.core.backend_sync import sync_classifier_support_shots_to_backend
from src.core.evaluator import evaluator
from src.core.few_shot_manager import classify_shot_source, few_shot_manager
from src.infrastructure.db import get_async_db
from src.infrastructure.minio_client import minio_client
from src.infrastructure.models import ModelClass, ModelEvaluationMetric, ModelVersion, SupportShot

router = APIRouter(tags=["Classifier MLOps"])


@router.post("/rebuild", response_model=ClassifierRebuildResponse, status_code=status.HTTP_201_CREATED)
async def rebuild_classifier_endpoint(request: ClassifierRebuildRequest):
    logger.info(f"Received classifier rebuild request: tag='{request.version_tag}', limit={request.sample_limit}")
    try:
        result = few_shot_manager.rebuild_classifier_from_verified_candidates(
            version_tag=request.version_tag,
            note=request.note,
            alpha=request.alpha,
            beta=request.beta,
            min_shots_per_class=request.min_shots_per_class,
            shots_per_class=request.shots_per_class,
            num_anchors=request.num_anchors,
            num_medoids=request.num_medoids,
            min_sharpness=request.min_sharpness,
            force=bool(request.force),
            sample_limit=request.sample_limit,
        )
        return ClassifierRebuildResponse(**result)
    except ValueError as e:
        logger.warning(f"Invalid classifier rebuild parameters: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        logger.error(f"Classifier rebuild failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Rebuild failed: {str(e)}",
        )


@router.get("/versions", response_model=List[ModelVersionItem])
async def list_classifier_versions(db: AsyncSession = Depends(get_async_db)):
    stmt = (
        select(ModelVersion)
        .where(ModelVersion.model_type == "CLASSIFIER")
        .order_by(ModelVersion.id.asc())
    )
    result = await db.execute(stmt)
    records = result.scalars().all()
    return [
        ModelVersionItem(
            id=r.id,
            model_type=r.model_type,
            version_tag=r.version_tag,
            is_active=r.is_active,
            note=r.note,
            created_at=r.created_at.isoformat() if r.created_at else None,
            phases=r.phases or [],
        )
        for r in records
    ]


@router.get("/versions/{version_id}/evaluation", response_model=ModelEvaluationResponse)
async def get_classifier_evaluation(version_id: int, db: AsyncSession = Depends(get_async_db)):
    v_stmt = select(ModelVersion).where(
        ModelVersion.id == version_id,
        ModelVersion.model_type == "CLASSIFIER",
    )
    v_res = await db.execute(v_stmt)
    version = v_res.scalar_one_or_none()
    if not version:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Classifier version #{version_id} not found",
        )

    m_stmt = (
        select(ModelEvaluationMetric)
        .where(ModelEvaluationMetric.model_id == version_id)
        .order_by(ModelEvaluationMetric.id.asc())
    )
    m_res = await db.execute(m_stmt)
    metrics_records = m_res.scalars().all()

    metric_items = [
        ModelMetricItem(
            metric_name=r.metric_name,
            metric_value=r.metric_value,
            split=r.split,
        )
        for r in metrics_records
    ]

    return ModelEvaluationResponse(
        version_id=version.id,
        version_tag=version.version_tag,
        is_active=version.is_active,
        created_at=version.created_at.isoformat() if version.created_at else None,
        metrics=metric_items,
        phases=version.phases or [],
    )


@router.get("/active/support-shots")
async def get_active_classifier_support_shots(
    sign_code: Optional[str] = Query(None, description="Optional sign code filter (e.g. P.102)"),
    db: AsyncSession = Depends(get_async_db),
):
    v_stmt = (
        select(ModelVersion)
        .where(ModelVersion.model_type == "CLASSIFIER", ModelVersion.is_active == True)
        .order_by(ModelVersion.id.desc())
    )
    v_res = await db.execute(v_stmt)
    active_ver = v_res.scalars().first()
    if not active_ver:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active classifier version found",
        )

    stmt = (
        select(ModelClass.sign_code, ModelClass.class_index, SupportShot.id, SupportShot.role, SupportShot.s3_key)
        .join(ModelClass, SupportShot.class_id == ModelClass.id)
        .where(SupportShot.model_id == active_ver.id)
        .order_by(ModelClass.class_index.asc(), SupportShot.id.asc())
    )
    if sign_code:
        stmt = stmt.where(ModelClass.sign_code == sign_code)

    res = await db.execute(stmt)
    rows = res.fetchall()
    shots = [
        {
            "id": str(shot_id),
            "sign_code": sc,
            "class_index": c_idx,
            "role": role,
            "s3_key": sk,
            "image_url": minio_client.build_public_url(sk) if sk else None,
            "source": classify_shot_source(sk),
        }
        for sc, c_idx, shot_id, role, sk in rows
    ]
    return {
        "version_id": active_ver.id,
        "version_tag": active_ver.version_tag,
        "total_shots": len(shots),
        "shots": shots,
    }


@router.post("/active/support-shots/sync-backend")
async def sync_active_classifier_support_shots_to_backend(
    replace_unpinned: bool = Query(
        False,
        description="False: only backfill missing shots; True: sync unpinned shots with active classifier",
    ),
):
    res = sync_classifier_support_shots_to_backend(replace_unpinned=replace_unpinned)
    if not res.get("synced"):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to sync active support shots to backend: {res.get('reason', 'unknown error')}",
        )
    return res


@router.get("/versions/{version_id}/support-diff", response_model=ClassifierSupportDiffResponse)
async def get_classifier_support_diff(
    version_id: int,
    compare_to: Optional[int] = Query(None, description="Reference classifier version ID (defaults to active version)"),
):
    try:
        res = few_shot_manager.get_support_diff(version_id=version_id, compare_to_id=compare_to)
        return ClassifierSupportDiffResponse(**res)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        logger.error(f"Support diff failed for version #{version_id}: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.get("/versions/{version_id}/evaluation/breakdown", response_model=ClassifierEvaluationBreakdownResponse)
async def get_classifier_evaluation_breakdown(
    version_id: int,
    compare_to: Optional[int] = Query(None, description="Reference classifier version ID (defaults to active version)"),
    split: str = Query("TEST", description="Evaluation split (TEST or VAL)"),
):
    try:
        comp = few_shot_manager.get_evaluation_comparison(
            version_id=version_id,
            compare_to_id=compare_to,
            split=split,
        )
        return ClassifierEvaluationBreakdownResponse(
            version_id=comp["version_id"],
            version_tag=comp["version_tag"],
            compare_to_version_id=comp["compare_to_version_id"],
            compare_to_version_tag=comp["compare_to_version_tag"],
            split=comp["split"],
            sample_count=comp["sample_count"],
            overall=comp["overall"],
            overall_items=comp["overall_items"],
            class_deltas=comp["class_deltas"],
            confusion_diffs=comp["confusion_diffs"],
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        logger.error(f"Evaluation breakdown failed for version #{version_id}: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.get("/versions/{version_id}/evaluation/samples", response_model=ClassifierEvaluationSamplesResponse)
async def get_classifier_evaluation_samples(
    version_id: int,
    compare_to: Optional[int] = Query(None, description="Reference classifier version ID (defaults to active version)"),
    split: str = Query("TEST", description="Evaluation split (TEST or VAL)"),
    change_type: str = Query("all", description="Filter: all, improved, regressed, or unchanged"),
    true_class_index: Optional[int] = Query(None, description="Filter by ground-truth class index"),
    pred_class_index: Optional[int] = Query(None, description="Filter by predicted class index (before or after)"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    try:
        comp = few_shot_manager.get_evaluation_comparison(
            version_id=version_id,
            compare_to_id=compare_to,
            split=split,
        )
        items = comp["sample_diffs"]
        if change_type != "all":
            items = [x for x in items if x["change_type"] == change_type]
        if true_class_index is not None:
            items = [x for x in items if x["true_class"]["class_index"] == true_class_index]
        if pred_class_index is not None:
            items = [
                x for x in items
                if x["before"]["class_index"] == pred_class_index or x["after"]["class_index"] == pred_class_index
            ]

        filtered_count = len(items)
        paged_items = items[offset : offset + limit]
        summary = dict(comp["summary"])
        summary["filtered_count"] = filtered_count

        return ClassifierEvaluationSamplesResponse(
            version_id=comp["version_id"],
            version_tag=comp["version_tag"],
            compare_to_version_id=comp["compare_to_version_id"],
            compare_to_version_tag=comp["compare_to_version_tag"],
            split=comp["split"],
            summary=summary,
            items=paged_items,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        logger.error(f"Evaluation samples failed for version #{version_id}: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.post("/versions/{version_id}/deploy", response_model=ModelDeployResponse)
async def deploy_classifier_version_endpoint(version_id: int):
    logger.info(f"Deploying classifier version #{version_id}")
    try:
        res = few_shot_manager.deploy_classifier_version(version_id)
        return ModelDeployResponse(**res)
    except ValueError as e:
        logger.warning(f"Deployment rejected: {e}")
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        logger.error(f"Deployment failed: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Deploy failed: {str(e)}")


@router.post("/rollback", response_model=ModelRollbackResponse)
async def rollback_classifier_version_endpoint():
    logger.info("Executing classifier version rollback")
    try:
        res = few_shot_manager.rollback_classifier_version()
        return ModelRollbackResponse(**res)
    except ValueError as e:
        logger.warning(f"Rollback rejected: {e}")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.error(f"Rollback failed: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Rollback failed: {str(e)}")


@router.post("/switch/{version_id}", response_model=ModelSwitchResponse)
async def switch_classifier_version_endpoint(version_id: int):
    logger.info(f"Switching classifier to version #{version_id}")
    try:
        res = few_shot_manager.switch_classifier_version(version_id)
        return ModelSwitchResponse(**res)
    except ValueError as e:
        logger.warning(f"Switch rejected: {e}")
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        logger.error(f"Switch failed: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Switch failed: {str(e)}")


@router.delete("/versions/{version_id}", response_model=ModelDeleteResponse)
async def delete_classifier_version_endpoint(version_id: int):
    logger.info(f"Deleting classifier version #{version_id}")
    try:
        res = few_shot_manager.delete_model_version(version_id, model_type="CLASSIFIER")
        return ModelDeleteResponse(**res)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    except Exception as e:
        logger.error(f"Delete classifier version #{version_id} failed: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Delete failed: {str(e)}")
