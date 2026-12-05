from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from loguru import logger
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas.models import (
    BackboneCreateRequest,
    BackboneDeleteResponse,
    BackboneVersionItem,
)
from src.infrastructure.db import get_async_db
from src.infrastructure.models import Backbone, CandidateEmbedding, EvaluationEmbedding

router = APIRouter(tags=["Backbone MLOps"])


async def _build_backbone_item(db: AsyncSession, backbone: Backbone) -> BackboneVersionItem:
    eval_cnt = (
        await db.execute(
            select(func.count(EvaluationEmbedding.id)).where(EvaluationEmbedding.backbone_id == backbone.id)
        )
    ).scalar_one()
    cand_cnt = (
        await db.execute(
            select(func.count(CandidateEmbedding.candidate_id)).where(CandidateEmbedding.backbone_id == backbone.id)
        )
    ).scalar_one()
    return BackboneVersionItem(
        id=backbone.id,
        backbone_tag=backbone.backbone_tag,
        embedding_dim=backbone.embedding_dim,
        input_size=backbone.input_size,
        artifact_path=backbone.artifact_path,
        is_active=backbone.is_active,
        note=backbone.note,
        evaluation_samples_count=int(eval_cnt or 0),
        candidate_embeddings_count=int(cand_cnt or 0),
        created_at=backbone.created_at.isoformat() if backbone.created_at else None,
    )


@router.get("", response_model=List[BackboneVersionItem])
async def list_backbones(db: AsyncSession = Depends(get_async_db)):
    res = await db.execute(select(Backbone).order_by(Backbone.id.asc()))
    rows = res.scalars().all()
    return [await _build_backbone_item(db, r) for r in rows]


@router.get("/active", response_model=BackboneVersionItem)
async def get_active_backbone(db: AsyncSession = Depends(get_async_db)):
    res = await db.execute(select(Backbone).where(Backbone.is_active == True).order_by(Backbone.id.desc()))
    row = res.scalars().first()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No active backbone found")
    return await _build_backbone_item(db, row)


@router.post("", response_model=BackboneVersionItem, status_code=status.HTTP_201_CREATED)
async def register_backbone(request: BackboneCreateRequest, db: AsyncSession = Depends(get_async_db)):
    existing = (
        await db.execute(select(Backbone).where(Backbone.backbone_tag == request.backbone_tag))
    ).scalar_one_or_none()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Backbone '{request.backbone_tag}' already exists",
        )

    if request.is_active:
        await db.execute(update(Backbone).values(is_active=False))

    row = Backbone(
        backbone_tag=request.backbone_tag,
        embedding_dim=request.embedding_dim,
        input_size=request.input_size,
        artifact_path=request.artifact_path,
        is_active=request.is_active,
        note=request.note,
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    logger.info(f"Registered backbone #{row.id} ({row.backbone_tag})")
    return await _build_backbone_item(db, row)


@router.post("/{backbone_id}/activate", response_model=BackboneVersionItem)
async def activate_backbone(backbone_id: int, db: AsyncSession = Depends(get_async_db)):
    row = (await db.execute(select(Backbone).where(Backbone.id == backbone_id))).scalar_one_or_none()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Backbone #{backbone_id} not found")

    await db.execute(update(Backbone).values(is_active=False))
    row.is_active = True
    await db.commit()
    await db.refresh(row)
    logger.info(f"Activated backbone #{row.id} ({row.backbone_tag})")
    return await _build_backbone_item(db, row)


@router.delete("/{backbone_id}", response_model=BackboneDeleteResponse)
async def delete_backbone(backbone_id: int, db: AsyncSession = Depends(get_async_db)):
    row = (await db.execute(select(Backbone).where(Backbone.id == backbone_id))).scalar_one_or_none()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Backbone #{backbone_id} not found")
    if row.is_active:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot delete active backbone #{backbone_id} ({row.backbone_tag})",
        )

    eval_cnt = (
        await db.execute(
            select(func.count(EvaluationEmbedding.id)).where(EvaluationEmbedding.backbone_id == backbone_id)
        )
    ).scalar_one()
    if int(eval_cnt or 0) > 0:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot delete backbone #{backbone_id} ({row.backbone_tag}): {eval_cnt} evaluation embeddings linked",
        )

    tag = row.backbone_tag
    await db.delete(row)
    await db.commit()
    logger.info(f"Deleted backbone #{backbone_id} ({tag})")
    return BackboneDeleteResponse(
        status="SUCCESS",
        message=f"Backbone #{backbone_id} ({tag}) deleted.",
        deleted_backbone_id=backbone_id,
        deleted_backbone_tag=tag,
    )
