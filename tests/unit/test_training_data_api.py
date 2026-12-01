from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient

from main import app
from src.api.v1.routes import training_data as td_route
from src.infrastructure.db import get_async_db


def _make_fake_async_db(
    active_cls_id: int = 2,
    active_created_at: datetime = datetime(2026, 11, 1, tzinfo=timezone.utc),
    model_class_rows=None,
):
    if model_class_rows is None:
        model_class_rows = [("P.102", "No entry")]

    class FakeAsyncSession:
        async def execute(self, stmt):
            sql_text = str(stmt)
            res = MagicMock()
            if "FROM model_versions" in sql_text and "is_active = true" in sql_text.lower():
                v_cls = SimpleNamespace(
                    id=active_cls_id,
                    model_type="CLASSIFIER",
                    version_tag="mobileclip_s2",
                    is_active=True,
                    created_at=active_created_at,
                    phases=None,
                    note=None,
                )
                v_det = SimpleNamespace(
                    id=1,
                    model_type="DETECTOR",
                    version_tag="yolo26n",
                    is_active=True,
                    created_at=active_created_at,
                )
                scalars = MagicMock()
                scalars.all.return_value = [v_cls, v_det]
                res.scalars.return_value = scalars
            elif "FROM model_versions" in sql_text:
                v_cls = SimpleNamespace(
                    id=active_cls_id,
                    model_type="CLASSIFIER",
                    version_tag="mobileclip_s2",
                    is_active=True,
                    created_at=active_created_at,
                    phases=None,
                    note=None,
                )
                res.scalar_one_or_none.return_value = v_cls
            elif "FROM model_classes" in sql_text:
                res.fetchall.return_value = model_class_rows
            else:
                res.fetchall.return_value = []
            return res

    async def override_get_async_db():
        yield FakeAsyncSession()

    return override_get_async_db


def test_training_data_sync_includes_catalog_shots(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        td_route,
        "sync_verified_candidates_from_backend",
        lambda: {"synced": True, "total_verified": 3, "updated_db_rows": 1, "inserted_db_rows": 2},
    )
    monkeypatch.setattr(
        td_route,
        "fetch_catalog_support_shots_from_backend",
        lambda persist_cache=True: {"I.407b": [{"s3_key": "support_shots/i407b.jpg"}]},
    )

    with TestClient(app) as client:
        resp = client.post("/api/v1/training-data/sync")
    assert resp.status_code == 200
    body = resp.json()
    assert body["synced"] is True
    assert body["total_verified"] == 3
    assert body["total_catalog_support_classes"] == 1


def test_training_data_status_and_diff_combine_verified_and_catalog_shots(
    monkeypatch: pytest.MonkeyPatch,
):
    app.dependency_overrides[get_async_db] = _make_fake_async_db()
    try:
        monkeypatch.setattr(td_route, "_load_catalog", lambda: [])
        monkeypatch.setattr(
            td_route,
            "_load_verified_cache",
            lambda: {
                "cand-1": {
                    "sign_code": "P.102",
                    "name_vi": "Đường cấm",
                    "name_en": "No entry",
                    "verified_at": "2026-11-10T00:00:00Z",
                    "s3_key": "candidates/p102.jpg",
                },
                "cand-2": {
                    "sign_code": "I.407b",
                    "name_vi": "Đường một chiều",
                    "name_en": "One way street",
                    "verified_at": "2026-11-12T00:00:00Z",
                    "s3_key": "candidates/i407b.jpg",
                },
            },
        )
        monkeypatch.setattr(
            td_route,
            "load_catalog_support_shots_cache",
            lambda: {
                "W.245": [
                    {
                        "s3_key": "support_shots/w245.jpg",
                        "image_url": "https://s3.signmap.site/stm-catalog-images/support_shots/w245.jpg",
                        "name_vi": "Cảnh báo mới",
                        "name_en": "Custom Warning",
                    }
                ],
                "P.999": [
                    {
                        "s3_key": "svg/p999.svg",
                        "name_vi": "SVG Only",
                        "name_en": "SVG Only",
                    }
                ],
            },
        )
        monkeypatch.setattr(
            td_route.minio_client,
            "build_public_url",
            lambda key: f"https://s3.signmap.site/stm-sign-crops/{key.lstrip('/')}",
        )

        with TestClient(app) as client:
            status_resp = client.get("/api/v1/training-data/status")
            diff_resp = client.get("/api/v1/training-data/class-distribution/diff")

        assert status_resp.status_code == 200
        status_body = status_resp.json()
        cls_pool = status_body["classifier_pool"]
        assert cls_pool["new_classes_count"] == 2
        assert [c["sign_code"] for c in cls_pool["new_classes"]] == ["I.407b", "W.245"]

        assert diff_resp.status_code == 200
        diff_body = diff_resp.json()
        assert len(diff_body["added_classes"]) == 2
        by_code = {c["sign_code"]: c for c in diff_body["added_classes"]}
        assert by_code["I.407b"]["source"] == "verified_candidate"
        assert by_code["I.407b"]["current_verified_count"] == 1
        assert by_code["I.407b"]["support_shot_count"] == 0
        assert by_code["I.407b"]["preview_image_url"] == "https://s3.signmap.site/stm-sign-crops/candidates/i407b.jpg"

        assert by_code["W.245"]["source"] == "support_shot"
        assert by_code["W.245"]["support_shot_count"] == 1
        assert by_code["W.245"]["preview_image_url"] == "https://s3.signmap.site/stm-catalog-images/support_shots/w245.jpg"
        assert "P.999" not in by_code

        assert len(diff_body["changed_classes"]) == 1
        assert diff_body["changed_classes"][0]["sign_code"] == "P.102"
        assert diff_body["changed_classes"][0]["delta_samples"] == 1
    finally:
        app.dependency_overrides.clear()
