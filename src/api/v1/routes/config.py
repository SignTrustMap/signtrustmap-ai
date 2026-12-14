from typing import Any, Dict, Optional, Tuple
from fastapi import APIRouter, HTTPException, status, Body
from loguru import logger
from pydantic import ValidationError
from src.core.config_manager import config_manager, normalize_config_key
from src.api.schemas.config import (
    ActiveLearningConfigUpdate,
    ClassifierConfigUpdate,
    ConfigResetResponse,
    DetectorConfigUpdate,
    FewShotSupportConfigUpdate,
    SystemConfigUpdate,
    TimoConfigUpdate,
)

router = APIRouter(tags=["Config"])

GROUP_SCHEMA_MAP = {
    "detector": DetectorConfigUpdate,
    "classifier": ClassifierConfigUpdate,
    "timo": TimoConfigUpdate,
    "few_shot_support": FewShotSupportConfigUpdate,
    "active_learning": ActiveLearningConfigUpdate,
    "system": SystemConfigUpdate,
}


def normalize_and_validate_group(group_name: str, payload: Optional[Any] = None) -> Tuple[str, Optional[Dict[str, Any]]]:
    norm_group = normalize_config_key(group_name)
    if norm_group not in GROUP_SCHEMA_MAP:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Configuration group '{group_name}' not found.",
        )
    if payload is None:
        return norm_group, None

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Configuration for group '{group_name}' must be an object.",
        )
    schema_cls = GROUP_SCHEMA_MAP[norm_group]
    validated = schema_cls(**payload)
    clean_updates = {k: v for k, v in validated.model_dump(exclude_unset=True).items() if v is not None}
    if norm_group == "few_shot_support" and clean_updates:
        current_group = config_manager.get_group("few_shot_support") or {}
        eff_min = int(clean_updates.get("min_shots_per_class", current_group.get("min_shots_per_class", 8)))
        eff_max = int(clean_updates.get("shots_per_class", current_group.get("shots_per_class", 16)))
        if eff_min > eff_max:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"min_shots_per_class ({eff_min}) cannot exceed shots_per_class ({eff_max}).",
            )
    return norm_group, clean_updates


@router.get("", response_model=Dict[str, Dict[str, Any]])
async def get_all_configuration():
    logger.debug("Retrieving all system configuration groups.")
    return config_manager.get_all()


@router.patch("", response_model=Dict[str, Dict[str, Any]])
async def update_all_configuration(updates: Dict[str, Any] = Body(...)):
    logger.info(f"Received bulk configuration update request: {updates}")
    cleaned_bulk: Dict[str, Dict[str, Any]] = {}
    try:
        for group_name, group_data in updates.items():
            norm_group, clean_data = normalize_and_validate_group(group_name, group_data)
            cleaned_bulk[norm_group] = clean_data
        return config_manager.update_bulk(cleaned_bulk)
    except ValidationError as e:
        logger.warning(f"Validation failed for bulk configuration: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.errors(),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating configuration: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Configuration update failed: {str(e)}",
        )


@router.get("/{group_name}", response_model=Dict[str, Any])
async def get_group_configuration(group_name: str):
    logger.debug(f"Retrieving configuration for group '{group_name}'.")
    norm_group, _ = normalize_and_validate_group(group_name)
    group_config = config_manager.get_group(norm_group)
    if group_config is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Configuration group '{group_name}' not found.",
        )
    return group_config


@router.patch("/{group_name}", response_model=Dict[str, Any])
async def update_group_configuration(group_name: str, updates: Dict[str, Any] = Body(...)):
    logger.info(f"Updating configuration for group '{group_name}': {updates}")
    try:
        norm_group, clean_updates = normalize_and_validate_group(group_name, updates)
        return config_manager.update_group(norm_group, clean_updates)
    except ValidationError as e:
        logger.warning(f"Validation error updating group '{group_name}': {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.errors(),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating group '{group_name}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Configuration update failed: {str(e)}",
        )


@router.post("/reset", response_model=ConfigResetResponse)
async def reset_system_configuration():
    logger.info("Received request to reset system configuration to defaults.")
    reset_config = config_manager.reset_config()
    return {
        "status": "RESET_SUCCESSFUL",
        "message": "Configuration restored to factory default settings.",
        "config": reset_config,
    }
