import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, HTTPException, status
from loguru import logger
from src.core.model_manager import model_manager
from src.api.schemas import (
    DetectorLoadRequest,
    DetectorLoadResponse,
    DetectorUnloadResponse,
    ModelListResponse,
    DetectorFileInfo,
    ClassifierFileInfo,
)

router = APIRouter(tags=["Models"])


def _format_size_human(size_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} TB"


def _scan_detectors(target_dir: Path, loaded_name: Optional[str]) -> List[DetectorFileInfo]:
    models: List[DetectorFileInfo] = []
    if target_dir.exists() and target_dir.is_dir():
        for file_path in sorted(target_dir.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in [".pt", ".onnx", ".engine"]:
                stat = file_path.stat()
                mod_time = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                fmt = file_path.suffix.lstrip(".").lower()
                is_curr_loaded = (loaded_name is not None and file_path.name == loaded_name)
                models.append(
                    DetectorFileInfo(
                        filename=file_path.name,
                        format=fmt,
                        size_bytes=stat.st_size,
                        size_human=_format_size_human(stat.st_size),
                        modified_at=mod_time,
                        is_loaded=is_curr_loaded,
                    )
                )
    return models


def _scan_classifiers(target_dir: Path, loaded_name: Optional[str]) -> List[ClassifierFileInfo]:
    models: List[ClassifierFileInfo] = []
    if target_dir.exists() and target_dir.is_dir():
        for file_path in sorted(target_dir.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in [".pt", ".onnx", ".engine"]:
                stat = file_path.stat()
                mod_time = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                fmt = file_path.suffix.lstrip(".").lower()
                is_curr_loaded = (loaded_name is not None and file_path.name == loaded_name)
                models.append(
                    ClassifierFileInfo(
                        filename=file_path.name,
                        format=fmt,
                        size_bytes=stat.st_size,
                        size_human=_format_size_human(stat.st_size),
                        modified_at=mod_time,
                        is_loaded=is_curr_loaded,
                    )
                )
    return models


@router.post("/load/detector", response_model=DetectorLoadResponse)
async def load_detector_endpoint(request: DetectorLoadRequest):
    logger.info(f"Received request to load detector model: {request.weights_name}")
    try:
        loaded_name = model_manager.load_detector(request.weights_name)
        fmt = os.path.splitext(loaded_name)[1].lstrip(".")
        return {
            "status": "LOADED",
            "loaded_detector": loaded_name,
            "format": fmt,
            "message": f"Detector model '{loaded_name}' successfully loaded into memory.",
        }
    except FileNotFoundError as e:
        logger.warning(f"Detector load failed: {e}")
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        logger.error(f"Error loading detector '{request.weights_name}': {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.post("/unload/detector", response_model=DetectorUnloadResponse)
async def unload_detector_endpoint():
    logger.info("Received request to unload detector model.")
    was_unloaded = model_manager.unload_detector()
    return {
        "status": "UNLOADED" if was_unloaded else "ALREADY_UNLOADED",
        "message": "Detector model unloaded." if was_unloaded else "No detector model currently loaded in memory.",
    }


@router.get("", response_model=ModelListResponse)
async def list_available_models():
    base_dir = Path(__file__).resolve().parent.parent.parent.parent.parent
    detectors_dir = base_dir / "weights" / "detectors"
    classifiers_dir = base_dir / "weights" / "classifiers"

    loaded_det = model_manager.get_loaded_detector_filename()
    loaded_cls = model_manager.get_loaded_classifier_filename()

    detectors = _scan_detectors(detectors_dir, loaded_det)
    classifiers = _scan_classifiers(classifiers_dir, loaded_cls)

    logger.debug(f"Retrieved {len(detectors)} detector(s) and {len(classifiers)} classifier(s).")
    return {
        "total_detectors": len(detectors),
        "total_classifiers": len(classifiers),
        "loaded_detector": loaded_det,
        "loaded_classifier": loaded_cls,
        "detectors": detectors,
        "classifiers": classifiers,
    }
