import shutil
from pathlib import Path
from typing import Dict, Any, List
import pytest
from fastapi.testclient import TestClient
from loguru import logger
from main import app


@pytest.fixture(scope="module")
def api_client():
    with TestClient(app) as client:
        yield client


def test_ai_it_05_r3_cec_strategy_api_fallback(api_client: TestClient, verified_images_dir: Path, mock_minio: Path):
    src_img = verified_images_dir / "11288.jpg"
    dest_img = mock_minio / "stm-sign-crops" / "raw" / "score_test.jpg"
    dest_img.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src_img, dest_img)

    payload = {
        "object_name": "raw/score_test.jpg",
        "strategy": "r3_cec",
        "aggregation_method": "avg",
    }
    resp = api_client.post("/api/v1/active-learning/detection/score", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["strategy"] == "r3_cec"

