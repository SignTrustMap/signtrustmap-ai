from types import SimpleNamespace
from typing import Dict, Any, List
from unittest.mock import MagicMock
import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from loguru import logger
from main import app
from src.api.v1.routes import inference as inference_route
from src.core.config import settings
from src.pipelines.inference_engine import inference_engine


@pytest.fixture(scope="module")
def api_client():
    with TestClient(app) as client:
        yield client


def test_ai_api_01_submission_unauthorized(api_client: TestClient):
    payload = {"media_objects": [{"media_type": "IMAGE", "bucket": "b", "object_key": "k.jpg"}]}
    resp_no_token = api_client.post("/api/v1/inference/submissions/sub_api_01", json=payload)
    assert resp_no_token.status_code in (403, 422)

    resp_bad_token = api_client.post(
        "/api/v1/inference/submissions/sub_api_01",
        json=payload,
        headers={"X-Internal-Token": "wrong_secret_token"},
    )
    assert resp_bad_token.status_code == 403
    logger.info("AI-API-01 verified: Unauthorized requests rejected with 403.")


def test_ai_api_02_early_classification_unauthorized(api_client: TestClient):
    payload = {
        "media_url": "http://example.com/test.jpg",
        "sign_id": "test_sign",
        "task_id": "test_task",
    }
    resp = api_client.post(
        "/api/v1/inference/early-classification",
        json=payload,
        headers={"X-Internal-Token": "invalid_token_xyz"},
    )
    assert resp.status_code == 403
    logger.info("AI-API-02 verified: Early classification rejects invalid internal token with 403.")


def test_ai_api_03_invalid_payload_validation(api_client: TestClient):
    resp = api_client.post(
        "/api/v1/inference/submissions/sub_api_03",
        json={"invalid_key": "unexpected_data"},
        headers={"X-Internal-Token": settings.INTERNAL_API_TOKEN},
    )
    assert resp.status_code == 422
    logger.info("AI-API-03 verified: Invalid payload schema yields 422 Unprocessable Entity.")


def test_ai_api_04_successful_submission_response_schema(api_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    mock_result = {
        "submission_id": "sub_api_04",
        "media_type": "IMAGE",
        "image_width": 1920,
        "image_height": 1080,
        "total_frames": 1,
        "signs": [
            {
                "track_id": None,
                "class_id": 20,
                "class_name": "No_parking",
                "confidence": 0.95,
                "detect_confidence": 0.92,
                "classify_confidence": 0.95,
                "top1": {"class_id": 20, "class_name": "No_parking", "confidence": 0.95},
                "top5": [],
                "box_xyxy": [100.0, 100.0, 200.0, 200.0],
                "best_frame_key": "signtrustmap/candidates/sub_api_04/frame.jpg",
                "sign_crop_key": "signtrustmap/candidates/sub_api_04/crop.jpg",
                "frame_index": 0,
                "timestamp_seconds": 0.0,
                "category": "Regulatory",
                "name_vi": "Cấm đỗ xe",
                "name_en": "No parking",
                "standard_code": "P.131a",
            }
        ],
    }

    monkeypatch.setattr(inference_engine, "process", lambda sid, objs: mock_result)

    payload = {
        "media_objects": [
            {"media_type": "IMAGE", "bucket": "signtrustmap", "object_key": "raw/image.jpg"}
        ]
    }
    resp = api_client.post(
        "/api/v1/inference/submissions/sub_api_04",
        json=payload,
        headers={"X-Internal-Token": settings.INTERNAL_API_TOKEN},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["submission_id"] == "sub_api_04"
    assert data["media_type"] == "IMAGE"
    assert len(data["signs"]) == 1
    assert data["signs"][0]["class_id"] == 20
    assert data["signs"][0]["standard_code"] == "P.131a"
    logger.info("AI-API-04 verified: Submission inference matches schema and returns 200.")


def _make_dummy_png_bytes(width: int = 200, height: int = 100) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[20:60, 40:80] = (0, 0, 255)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_ai_api_05_inference_test_invalid_image(api_client: TestClient):
    resp = api_client.post(
        "/api/v1/inference/test",
        files={"file": ("broken.jpg", b"not-an-image", "image/jpeg")},
    )
    assert resp.status_code == 400


def test_ai_api_06_inference_test_custom_classifier_version_and_new_class(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    dummy_bytes = _make_dummy_png_bytes(200, 100)

    fake_detector = MagicMock()
    fake_detector.detect.return_value = [
        {
            "class_id": 0,
            "class_name": "traffic_sign",
            "confidence": 0.91,
            "box_xyxy": [40.0, 20.0, 80.0, 60.0],
        }
    ]

    captured_kwargs: Dict[str, Any] = {}

    class FakeClassifier:
        _class_ids = [0]

        def crop_box(self, image, box):
            return image[20:60, 40:80]

        def classify_crops_batch(self, crops, **kwargs):
            captured_kwargs.update(kwargs)
            return [
                {
                    "top1": {
                        "class_id": 1,
                        "class_name": "One way street",
                        "confidence": 0.88,
                        "classify_confidence": 0.88,
                        "standard_code": "I.407b",
                        "name_vi": "Đường một chiều",
                    },
                    "top5": [
                        {
                            "class_id": 1,
                            "class_name": "One way street",
                            "confidence": 0.88,
                            "classify_confidence": 0.88,
                            "standard_code": "I.407b",
                            "name_vi": "Đường một chiều",
                        }
                    ],
                }
            ]

    monkeypatch.setattr(inference_route.model_manager, "get_detector", lambda: fake_detector)
    monkeypatch.setattr(inference_route.model_manager, "get_classifier", lambda: FakeClassifier())
    monkeypatch.setattr(
        inference_route,
        "_upload_test_image_to_minio",
        lambda tmp_path, ext, content_type=None: (
            "stm-sign-crops/inference-tests/test06.png",
            "https://s3.signmap.site/stm-sign-crops/inference-tests/test06.png",
        ),
    )
    saved_records: List[Dict[str, Any]] = []

    def _fake_save(rec):
        saved_records.append(rec)
        return {"test_id": 101, "created_at": "2026-12-01T13:20:00+00:00"}

    monkeypatch.setattr(inference_route, "_save_inference_test_run", _fake_save)
    monkeypatch.setattr(
        inference_route,
        "_resolve_test_versions_context",
        lambda version_id: {
            "detector_info": {"version_id": 1, "version_tag": "yolo26n", "is_active": True, "total_classes": None},
            "classifier_info": {"version_id": 9, "version_tag": "classifier-v2.3", "is_active": False},
            "active_cls_id": 2,
            "target_cls_id": 9,
            "active_sign_codes": {"P.102"},
            "custom_weights": torch.zeros((512, 2), dtype=torch.float32),
            "custom_bias": torch.zeros(2, dtype=torch.float32),
            "target_class_map": {0: "No entry", 1: "One way street"},
            "target_class_metadata": {
                0: {"standard_code": "P.102", "name_vi": "Đường cấm"},
                1: {"standard_code": "I.407b", "name_vi": "Đường một chiều"},
            },
        },
    )

    resp = api_client.post(
        "/api/v1/inference/test",
        files={"file": ("sign.png", dummy_bytes, "image/png")},
        data={"classifier_version_id": "9", "detect_conf": "0.25"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["test_id"] == 101
    assert body["s3_key"] == "stm-sign-crops/inference-tests/test06.png"
    assert body["image_url"] == "https://s3.signmap.site/stm-sign-crops/inference-tests/test06.png"
    assert body["detections_count"] == 1
    assert len(saved_records) == 1
    assert body["status"] == "DETECTED"
    assert body["image_width"] == 200
    assert body["image_height"] == 100
    assert body["classifier_version"]["version_id"] == 9
    assert body["classifier_version"]["is_active"] is False
    assert body["classifier_version"]["total_classes"] == 2
    assert len(body["detections"]) == 1
    det = body["detections"][0]
    assert det["source"] == "detector"
    assert det["box_xyxy"] == [40.0, 20.0, 80.0, 60.0]
    assert det["box_yolo"] == [0.3, 0.4, 0.2, 0.4]
    assert det["top1"]["standard_code"] == "I.407b"
    assert det["top1"]["is_new_in_version"] is True
    assert captured_kwargs["timo_weights"].shape == (512, 2)


def test_ai_api_07_inference_test_fallback_full_image(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    dummy_bytes = _make_dummy_png_bytes(100, 80)

    fake_detector = MagicMock()
    fake_detector.detect.return_value = []

    class FakeClassifier:
        _class_ids = [0]

        def crop_box(self, image, box):
            return image

        def classify_crops_batch(self, crops, **kwargs):
            return [
                {
                    "top1": {
                        "class_id": 0,
                        "class_name": "No entry",
                        "confidence": 0.93,
                        "classify_confidence": 0.93,
                        "standard_code": "P.102",
                        "name_vi": "Đường cấm",
                    },
                    "top5": [],
                }
            ]

    monkeypatch.setattr(inference_route.model_manager, "get_detector", lambda: fake_detector)
    monkeypatch.setattr(inference_route.model_manager, "get_classifier", lambda: FakeClassifier())
    monkeypatch.setattr(
        inference_route,
        "_upload_test_image_to_minio",
        lambda tmp_path, ext, content_type=None: (
            "stm-sign-crops/inference-tests/test07.png",
            "https://s3.signmap.site/stm-sign-crops/inference-tests/test07.png",
        ),
    )
    monkeypatch.setattr(
        inference_route,
        "_save_inference_test_run",
        lambda rec: {"test_id": 102, "created_at": "2026-12-01T13:21:00+00:00"},
    )
    monkeypatch.setattr(
        inference_route,
        "_resolve_test_versions_context",
        lambda version_id: {
            "detector_info": {"version_id": 1, "version_tag": "yolo26n", "is_active": True, "total_classes": None},
            "classifier_version_id": 2,
            "classifier_info": {"version_id": 2, "version_tag": "mobileclip_s2", "is_active": True},
            "active_cls_id": 2,
            "target_cls_id": 2,
            "active_sign_codes": {"P.102"},
            "custom_weights": None,
            "custom_bias": None,
            "target_class_map": None,
            "target_class_metadata": None,
        },
    )

    resp = api_client.post(
        "/api/v1/inference/test",
        files={"file": ("sign.png", dummy_bytes, "image/png")},
        data={"fallback_full_image": "true"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["test_id"] == 102
    assert body["status"] == "DETECTED"
    assert len(body["detections"]) == 1
    det = body["detections"][0]
    assert det["source"] == "full_image_fallback"
    assert det["box_yolo"] == [0.5, 0.5, 1.0, 1.0]
    assert det["top1"]["is_new_in_version"] is False


def test_ai_api_08_inference_test_history_list_get_delete(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    sample_item = {
        "test_id": 101,
        "status": "DETECTED",
        "original_filename": "sign.png",
        "s3_key": "stm-sign-crops/inference-tests/test06.png",
        "image_url": "https://s3.signmap.site/stm-sign-crops/inference-tests/test06.png",
        "image_width": 200,
        "image_height": 100,
        "detect_conf": 0.35,
        "fallback_full_image": False,
        "detector_version": {"version_id": 1, "version_tag": "yolo26n", "is_active": True, "total_classes": None},
        "classifier_version": {"version_id": 9, "version_tag": "classifier-v2.3", "is_active": False, "total_classes": 101},
        "inference_time_ms": 42.5,
        "detections_count": 0,
        "detections": [],
        "created_at": "2026-12-01T13:20:00+00:00",
    }

    monkeypatch.setattr(
        inference_route,
        "_list_inference_test_history",
        lambda classifier_version_id, limit, offset: {"total": 1, "items": [sample_item]},
    )
    monkeypatch.setattr(inference_route, "_get_inference_test_by_id", lambda tid: sample_item)
    monkeypatch.setattr(inference_route, "_delete_inference_test_by_id", lambda tid: {"deleted": True, "test_id": tid})

    list_resp = api_client.get("/api/v1/inference/test/history?classifier_version_id=9")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1
    assert list_resp.json()["items"][0]["test_id"] == 101

    detail_resp = api_client.get("/api/v1/inference/test/history/101")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["image_url"] == sample_item["image_url"]

    del_resp = api_client.delete("/api/v1/inference/test/history/101")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"deleted": True, "test_id": 101}

