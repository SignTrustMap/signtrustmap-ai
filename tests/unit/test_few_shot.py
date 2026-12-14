import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from loguru import logger

import src.core.few_shot_manager as fsm_module
import src.core.model_manager as mm_module
from src.core.class_manager import ClassManager
from src.core.evaluator import Evaluator
from src.core.few_shot_manager import FewShotSupportManager, compute_sharpness
from src.infrastructure.models import ModelClass, SupportShot, TextEmbedding


def test_ai_fs_01_compute_sharpness():
    assert compute_sharpness(None) == 0.0
    assert compute_sharpness(np.zeros((0, 0, 3), dtype=np.uint8)) == 0.0

    smooth = np.full((50, 50, 3), 128, dtype=np.uint8)
    assert compute_sharpness(smooth) == 0.0

    textured = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
    sharpness = compute_sharpness(textured)
    assert sharpness > 0.0
    logger.info(f"AI-FS-01 verified: Laplacian sharpness computed successfully ({sharpness:.2f}).")


def test_ai_fs_02_preserve_pinned_shots():
    manager = FewShotSupportManager()
    candidates = [
        {"id": "c1", "is_pinned": True, "score": 0.1},
        {"id": "c2", "is_pinned": False, "score": 0.9},
        {"id": "c3", "is_pinned": True, "score": 0.2},
    ]
    feats = np.random.randn(3, 8)
    selected = manager.select_support_shots(candidates, visual_features=feats, total_shots=2)
    selected_ids = {item["id"] for item in selected}
    assert "c1" in selected_ids
    assert "c3" in selected_ids
    logger.info("AI-FS-02 verified: Pinned support shots preserved unconditionally.")


def test_ai_fs_03_pool_within_budget():
    manager = FewShotSupportManager()
    candidates = [
        {"id": "s1", "box_xyxy": [0, 0, 10, 10]},
        {"id": "s2", "box_xyxy": [0, 0, 20, 20]},
    ]
    selected = manager.select_support_shots(candidates, total_shots=5, num_anchors=1)
    assert len(selected) == 2
    assert selected[0]["role"] == "ANCHOR"
    assert selected[1]["role"] == "MEDOID"
    logger.info("AI-FS-03 verified: Small pool retains all candidates with appropriate roles.")


def test_ai_fs_04_default_configurations():
    manager = FewShotSupportManager()
    cfg = manager.get_support_config()
    assert cfg["shots_per_class"] >= 1
    assert cfg["num_anchors"] >= 1
    assert cfg["num_medoids"] >= 1
    assert cfg["min_crop_size"] >= 1
    assert cfg["min_sharpness"] >= 0.0

    timo_cfg = manager.get_timo_config()
    assert timo_cfg["alpha"] > 0
    assert 0.0 < timo_cfg["beta"] <= 1.0
    logger.info("AI-FS-04 verified: Support manager configurations match expected defaults.")


def test_ai_fs_05_resolve_unique_class_name():
    used = {"No entry", "One way street"}
    meta = {
        "I.407b": {"name_en": "One way street"},
        "W.999": {"name_en": "X" * 120},
    }
    name1 = FewShotSupportManager._resolve_unique_class_name("I.407b", meta, used, 100)
    assert name1 == "One way street (I.407b)"
    assert len(name1) <= 100

    name2 = FewShotSupportManager._resolve_unique_class_name("W.999", meta, used, 101)
    assert len(name2) == 100

    name3 = FewShotSupportManager._resolve_unique_class_name("Z.001", {}, used, 102)
    assert name3 == "Z.001"


def test_ai_fs_06_evaluator_ignores_zero_support_new_classes():
    ev = Evaluator(device="cpu")
    logits = torch.tensor([
        [10.0, 0.0, -5.0],
        [0.0, 10.0, -5.0],
    ])
    targets = torch.tensor([0, 1], dtype=torch.long)
    metrics = ev.compute_metrics(logits, targets)
    assert metrics["top1_accuracy"] == 100.0
    assert metrics["macro_f1"] == 1.0


def test_ai_fs_07_evaluator_compare_mismatched_class_counts(monkeypatch: pytest.MonkeyPatch):
    ev = Evaluator(device="cpu")
    features = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    targets = torch.tensor([0, 1], dtype=torch.long)
    monkeypatch.setattr(
        ev,
        "load_evaluation_dataset_with_meta",
        lambda split="TEST", **kwargs: ([1, 2], ["a.jpg", "b.jpg"], features, targets),
    )

    w_old = torch.eye(4, 2)
    b_old = torch.zeros(2)
    w_new = torch.zeros(4, 3)
    w_new[0, 2] = 10.0
    w_new[1, 1] = 10.0
    b_new = torch.zeros(3)

    comp = ev.compare_classifier_weights(
        weights_before=w_new,
        bias_before=b_new,
        weights_after=w_old,
        bias_after=b_old,
        class_meta={0: ("P.102", "No entry"), 1: ("P.103a", "No cars"), 2: ("I.407b", "One way")},
    )
    assert comp["sample_count"] == 2
    assert any(d["pred_class_index"] == 2 for d in comp["confusion_diffs"])


def test_ai_fs_08_rebuild_expands_new_classes_with_ai_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    manager = FewShotSupportManager()
    manager.config = SimpleNamespace(
        classifier_prompt_template="ai setting prompt of {} sign.",
        get=lambda key, default=None: default,
    )

    fake_base = tmp_path / "repo"
    (fake_base / "working" / "data").mkdir(parents=True)
    (fake_base / "configs").mkdir(parents=True)
    (fake_base / "configs" / "vietnam_traffic_sign_catalog.json").write_text("[]", encoding="utf-8")

    verified_cache = {
        "cand-1": {
            "sign_code": "I.407b",
            "name_en": "One way street",
            "name_vi": "Đường một chiều",
            "category": "INDICATION",
            "s3_key": "candidates/sub1/c1.jpg",
        }
    }
    (fake_base / "working" / "data" / "verified_signs_cache.json").write_text(
        json.dumps(verified_cache),
        encoding="utf-8",
    )

    monkeypatch.setattr(fsm_module, "sync_verified_candidates_from_backend", lambda: {"synced": True})
    monkeypatch.setattr(
        fsm_module,
        "fetch_catalog_support_shots_from_backend",
        lambda: {
            "W.245": [
                {
                    "s3_key": "catalog/support-shots/W.245.jpg",
                    "role": "ANCHOR",
                    "is_pinned": True,
                    "is_primary": True,
                    "sharpness": 50.0,
                    "name_en": "Custom Warning",
                    "name_vi": "Cảnh báo tùy chỉnh",
                    "slug": "W.245",
                    "prompt": "BE CUSTOM PROMPT SHOULD BE IGNORED",
                }
            ]
        },
    )

    v0 = np.zeros(8, dtype=np.float32)
    v0[0] = 1.0
    v1 = np.zeros(8, dtype=np.float32)
    v1[1] = 1.0
    v2 = np.zeros(8, dtype=np.float32)
    v2[2] = 1.0

    monkeypatch.setattr(fsm_module.minio_client, "list_bucket_keys", lambda bucket: None)
    monkeypatch.setattr(fsm_module, "compute_embedding_from_s3_key", lambda sk: v2)

    captured_prompts: List[str] = []

    class FakeClassifier:
        def _encode_prompts(self, prompts: List[str]) -> torch.Tensor:
            captured_prompts.extend(prompts)
            vecs = []
            for idx in range(len(prompts)):
                vec = torch.zeros(8, dtype=torch.float32)
                vec[idx + 1] = 1.0
                vecs.append(vec)
            return torch.stack(vecs, dim=0)

    monkeypatch.setattr(mm_module.model_manager, "get_classifier", lambda: FakeClassifier())
    monkeypatch.setattr(
        fsm_module.evaluator,
        "evaluate_and_persist",
        lambda **kwargs: {"top1_accuracy": 95.0, "top5_accuracy": 100.0, "macro_f1": 0.95, "latency_ms": 1.0},
    )
    monkeypatch.setattr(fsm_module.evaluator, "get_metrics_for_model", lambda **kwargs: [])

    saved_objects: List[Any] = []

    class FakeQuery:
        def __init__(self, result):
            self._result = result

        def filter(self, *args, **kwargs):
            return self

        def order_by(self, *args, **kwargs):
            return self

        def first(self):
            return self._result

        def update(self, *args, **kwargs):
            return 1

    class FakeSession:
        def __init__(self, engine):
            self._next_id = 100

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def query(self, model):
            return FakeQuery(SimpleNamespace(id=2, version_tag="mobileclip_s2"))

        def execute(self, stmt):
            sql_text = str(stmt)
            res = MagicMock()
            if "FROM model_versions" in sql_text:
                res.all.return_value = [("mobileclip_s2",)]
            elif "FROM model_classes" in sql_text and "text_embeddings" not in sql_text and "support_shots" not in sql_text:
                res.fetchall.return_value = [(10, 0, "P.102", "No entry")]
            elif "FROM candidate_embeddings" in sql_text:
                res.fetchall.return_value = [("cand-1", v1.tolist(), "candidates/sub1/c1.jpg")]
            elif "FROM support_shots" in sql_text:
                res.fetchall.return_value = [(0, "ANCHOR", v0.tolist(), "baseline/p102.jpg")]
            elif "FROM text_embeddings" in sql_text:
                res.fetchall.return_value = [(0, v0.tolist())]
            else:
                res.fetchall.return_value = []
            return res

        def add(self, obj):
            if getattr(obj, "id", None) is None:
                obj.id = self._next_id
                self._next_id += 1
            saved_objects.append(obj)

        def flush(self):
            return None

        def commit(self):
            return None

    monkeypatch.setattr(fsm_module, "Session", FakeSession)
    monkeypatch.setattr(fsm_module, "Path", lambda *args: fake_base / "src" / "core" / "few_shot_manager.py")

    res = manager.rebuild_classifier_from_verified_candidates(
        version_tag="classifier-v2.2",
        min_shots_per_class=1,
    )
    assert res["status"] == "SUCCESS"

    saved_classes = [o for o in saved_objects if isinstance(o, ModelClass)]
    assert [c.sign_code for c in saved_classes] == ["P.102", "I.407b", "W.245"]
    assert [c.class_index for c in saved_classes] == [0, 1, 2]

    assert captured_prompts == [
        "ai setting prompt of One way street sign.",
        "ai setting prompt of Custom Warning sign.",
    ]

    saved_texts = [o for o in saved_objects if isinstance(o, TextEmbedding)]
    assert len(saved_texts) == 3

    saved_shots = [o for o in saved_objects if isinstance(o, SupportShot)]
    assert len(saved_shots) == 3

    ckpt = torch.load(fake_base / "working" / "embeddings" / "timo_classifier-v2.2.pt", map_location="cpu")
    assert ckpt["weights"].shape == (8, 3)
    assert ckpt["meta"]["num_classes"] == 3


def test_ai_fs_09_class_manager_resolves_new_class_metadata(tmp_path: Path):
    cm = object.__new__(ClassManager)
    cm._base_dir = tmp_path
    cm._catalog_file = tmp_path / "vietnam_traffic_sign_catalog.json"
    cm._catalog_meta_cache_file = tmp_path / "catalog_metadata_cache.json"
    cm._verified_cache_file = tmp_path / "verified_signs_cache.json"
    cm._catalog_file.write_text(
        json.dumps([
            {
                "signCode": "I.407b",
                "nameVi": "Đường một chiều",
                "nameEn": "One way street",
                "category": {"code": "INDICATION"},
            }
        ]),
        encoding="utf-8",
    )
    meta = cm._load_sign_code_metadata()
    assert meta["I.407b"]["standard_code"] == "I.407b"
    assert meta["I.407b"]["name_vi"] == "Đường một chiều"
    assert meta["I.407b"]["category"] == "INDICATION"


def test_ai_fs_10_rebuild_deduplicates_cross_class_and_preserves_stable_medoids(tmp_path: Path, monkeypatch):
    import src.core.few_shot_manager as fsm_module
    from src.infrastructure.models import ModelClass, SupportShot

    fake_base = tmp_path / "repo"
    (fake_base / "working" / "data").mkdir(parents=True, exist_ok=True)
    (fake_base / "working" / "embeddings").mkdir(parents=True, exist_ok=True)

    (fake_base / "working" / "data" / "verified_signs_cache.json").write_text(
        json.dumps(
            {
                "cand-shared": {
                    "sign_code": "R.302b",
                    "name_en": "Keep left",
                    "name_vi": "Phải đi vòng sang bên trái",
                    "s3_key": "stm-sign-crops/candidates/shared.jpg",
                }
            }
        ),
        encoding="utf-8",
    )

    cfg = MagicMock()
    cfg.classifier_prompt_template = "a photo of a {} traffic sign."
    cfg.get.return_value = {}
    manager = FewShotSupportManager(config=cfg)

    monkeypatch.setattr(fsm_module, "sync_verified_candidates_from_backend", lambda: 1)
    monkeypatch.setattr(
        fsm_module,
        "fetch_catalog_support_shots_from_backend",
        lambda: {
            "P.123b": [
                {"s3_key": "stm-sign-crops/candidates/cat-extra-1.jpg", "role": "MEDOID", "is_pinned": False},
                {"s3_key": "stm-sign-crops/candidates/cat-extra-2.jpg", "role": "MEDOID", "is_pinned": False},
                {"s3_key": "support_shots/P.123b/sample_01.jpg", "role": "MEDOID", "is_pinned": False},
            ]
        },
    )
    monkeypatch.setattr(fsm_module, "compute_embedding_from_s3_key", lambda sk: np.ones(8, dtype=np.float32))
    monkeypatch.setattr(fsm_module.minio_client, "list_bucket_keys", lambda bucket: None)
    monkeypatch.setattr(
        fsm_module.evaluator,
        "evaluate_and_persist",
        lambda **kwargs: {"top1_accuracy": 71.5, "top5_accuracy": 87.0, "macro_f1": 0.71, "latency_ms": 0.01},
    )
    monkeypatch.setattr(fsm_module.evaluator, "get_metrics_for_model", lambda **kwargs: [])

    class FakeClassifier:
        def _encode_prompts(self, prompts):
            return torch.ones((len(prompts), 8), dtype=torch.float32)

    import src.core.model_manager as mm_module

    monkeypatch.setattr(mm_module.model_manager, "get_classifier", lambda: FakeClassifier())

    v0 = np.array([1.0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    v1 = np.array([0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    saved_objects = []

    class FakeQuery:
        def __init__(self, first_obj):
            self._first = first_obj

        def filter(self, *args, **kwargs):
            return self

        def order_by(self, *args, **kwargs):
            return self

        def first(self):
            return self._first

        def update(self, *args, **kwargs):
            return 1

    p123b_supp = [
        (1, "MEDOID", v0.tolist(), f"support_shots/P.123b/sample_{i:02d}.jpg")
        for i in range(1, 13)
    ]
    r301b_supp = [
        (0, "MEDOID", v0.tolist(), "candidates/shared.jpg"),
        (0, "MEDOID", v0.tolist(), "support_shots/R.301b/sample_01.jpg"),
    ]

    class FakeSession:
        def __init__(self, engine):
            self._next_id = 200

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def query(self, model):
            return FakeQuery(SimpleNamespace(id=5, version_tag="classifier-v2.1"))

        def execute(self, stmt):
            sql_text = str(stmt)
            res = MagicMock()
            if "FROM model_versions" in sql_text:
                res.all.return_value = [("classifier-v2.1",)]
            elif "FROM model_classes" in sql_text and "text_embeddings" not in sql_text and "support_shots" not in sql_text:
                res.fetchall.return_value = [
                    (10, 0, "R.301b", "Keep right"),
                    (11, 1, "P.123b", "No turn right"),
                ]
            elif "FROM candidate_embeddings" in sql_text:
                res.fetchall.return_value = [("cand-shared", v1.tolist(), "stm-sign-crops/candidates/shared.jpg")]
            elif "FROM support_shots" in sql_text:
                res.fetchall.return_value = r301b_supp + p123b_supp
            elif "FROM text_embeddings" in sql_text:
                res.fetchall.return_value = [(0, v0.tolist()), (1, v0.tolist())]
            else:
                res.fetchall.return_value = []
            return res

        def add(self, obj):
            if getattr(obj, "id", None) is None:
                obj.id = self._next_id
                self._next_id += 1
            saved_objects.append(obj)

        def flush(self):
            return None

        def commit(self):
            return None

    monkeypatch.setattr(fsm_module, "Session", FakeSession)
    monkeypatch.setattr(fsm_module, "Path", lambda *args: fake_base / "src" / "core" / "few_shot_manager.py")

    res = manager.rebuild_classifier_from_verified_candidates(
        version_tag="classifier-v2.12",
        min_shots_per_class=1,
    )
    assert res["status"] == "SUCCESS"

    saved_classes = {o.id: o.sign_code for o in saved_objects if isinstance(o, ModelClass)}
    shots_by_code = {}
    for o in saved_objects:
        if isinstance(o, SupportShot):
            shots_by_code.setdefault(saved_classes[o.class_id], []).append(o.s3_key)

    assert "candidates/shared.jpg" not in shots_by_code["R.301b"]
    assert "stm-sign-crops/candidates/shared.jpg" in shots_by_code["R.302b"]
    assert shots_by_code["P.123b"] == [f"support_shots/P.123b/sample_{i:02d}.jpg" for i in range(1, 13)]


def test_ai_fs_11_delete_model_version_guards_and_relinks_to_v21(tmp_path: Path, monkeypatch):
    import src.core.few_shot_manager as fsm_module
    from src.infrastructure.models import ActiveLearningRecord, CandidateEmbedding, ModelArtifact, ModelVersion

    manager = FewShotSupportManager(config=MagicMock())
    artifact_file = tmp_path / "timo_classifier-v2.11.pt"
    artifact_file.write_bytes(b"dummy")

    target_active = SimpleNamespace(id=5, model_type="CLASSIFIER", version_tag="classifier-v2.1", is_active=True)
    target_inactive = SimpleNamespace(id=17, model_type="CLASSIFIER", version_tag="classifier-v2.11", is_active=False)
    al_rec_same = SimpleNamespace(id=1, model_id=17, class_id=101, candidate_id="c-1")
    al_rec_new_cls = SimpleNamespace(id=2, model_id=17, class_id=102, candidate_id="c-2")
    deleted_objs = []

    class FakeQuery:
        def __init__(self, model):
            self.model = model
            self._filters = []

        def filter(self, *args):
            self._filters.append(args)
            return self

        def order_by(self, *args):
            return self

        def count(self):
            if self.model is ModelArtifact:
                return 0
            return 2

        def first(self):
            if self.model is ModelVersion:
                vals = [getattr(getattr(expr, "right", None), "value", None) for group in self._filters for expr in group]
                cols = [getattr(getattr(expr, "left", None), "key", None) for group in self._filters for expr in group]
                if "is_active" in cols or "version_tag" in cols:
                    return target_active
                if 5 in vals:
                    return target_active
                return target_inactive
            return None

        def all(self):
            if self.model is ActiveLearningRecord:
                return [al_rec_same, al_rec_new_cls]
            return []

        def update(self, values):
            if self.model is CandidateEmbedding:
                return 1
            return 0

    class FakeSession:
        def __init__(self, engine):
            self._class_call = 0

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def query(self, model):
            return FakeQuery(model)

        def execute(self, stmt):
            sql = str(stmt)
            res = MagicMock()
            if "FROM model_classes" in sql:
                self._class_call += 1
                if self._class_call == 1:
                    res.fetchall.return_value = [(101, "P.102"), (102, "R.302b")]
                else:
                    res.fetchall.return_value = [(11, "P.102"), (12, "R.301b")]
            elif "FROM model_artifacts" in sql:
                res.fetchall.return_value = [(str(artifact_file),)]
            else:
                res.fetchall.return_value = []
            return res

        def delete(self, obj):
            deleted_objs.append(obj)

        def commit(self):
            return None

    monkeypatch.setattr(fsm_module, "Session", FakeSession)
    monkeypatch.setattr(manager, "_infer_fallback_class_id", lambda **kwargs: 12)

    try:
        manager.delete_model_version(5, model_type="CLASSIFIER")
        assert False, "Expected RuntimeError for active version"
    except RuntimeError:
        pass

    res = manager.delete_model_version(17, model_type="CLASSIFIER")
    assert res["status"] == "SUCCESS"
    assert res["deleted_version_id"] == 17
    assert res["relinked_records"] == 3
    assert str(artifact_file) in res["deleted_artifacts"]
    assert not artifact_file.exists()
    assert al_rec_same.model_id == 5 and al_rec_same.class_id == 11
    assert al_rec_new_cls.model_id == 5 and al_rec_new_cls.class_id == 12
    assert deleted_objs == [target_inactive]


def test_ai_fs_12_backbone_routes(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api.v1.routes.backbones import router as backbones_router
    from src.infrastructure.db import get_async_db

    b1 = SimpleNamespace(
        id=1,
        backbone_tag="mobileclip_s2",
        embedding_dim=512,
        input_size=256,
        artifact_path="weights/classifiers/mobileclip_s2.engine",
        is_active=True,
        note="Bootstrap",
        created_at=None,
    )
    b2 = SimpleNamespace(
        id=2,
        backbone_tag="mobileclip_b",
        embedding_dim=512,
        input_size=224,
        artifact_path="weights/classifiers/mobileclip_b.pt",
        is_active=False,
        note="Candidate",
        created_at=None,
    )
    store = [b1, b2]

    class FakeResult:
        def __init__(self, rows=None, scalar=None):
            self._rows = rows or []
            self._scalar = scalar

        def scalars(self):
            return self

        def all(self):
            return self._rows

        def first(self):
            return self._rows[0] if self._rows else None

        def scalar_one_or_none(self):
            return self._rows[0] if self._rows else None

        def scalar_one(self):
            return self._scalar

    class FakeAsyncDB:
        async def execute(self, stmt):
            sql = str(stmt)
            if "count(" in sql.lower():
                return FakeResult(scalar=0)
            if "WHERE backbones.is_active" in sql:
                return FakeResult(rows=[b for b in store if b.is_active])
            if "WHERE backbones.id" in sql:
                return FakeResult(rows=[b2])
            if "WHERE backbones.backbone_tag" in sql:
                return FakeResult(rows=[])
            return FakeResult(rows=store)

        def add(self, obj):
            obj.id = len(store) + 1
            obj.created_at = None
            store.append(obj)

        async def commit(self):
            return None

        async def refresh(self, obj):
            return None

        async def delete(self, obj):
            store.remove(obj)

    app = FastAPI()
    app.include_router(backbones_router, prefix="/api/v1/backbones")

    async def override_db():
        yield FakeAsyncDB()

    app.dependency_overrides[get_async_db] = override_db
    client = TestClient(app)

    assert len(client.get("/api/v1/backbones").json()) == 2
    assert client.get("/api/v1/backbones/active").json()["backbone_tag"] == "mobileclip_s2"
    created = client.post(
        "/api/v1/backbones",
        json={"backbone_tag": "vit_b_16", "embedding_dim": 512, "input_size": 224},
    )
    assert created.status_code == 201
    assert created.json()["backbone_tag"] == "vit_b_16"
    deleted = client.delete("/api/v1/backbones/2")
    assert deleted.status_code == 200
    assert deleted.json()["deleted_backbone_id"] == 2


def test_ai_fs_13_pinned_medoids_are_never_replaced(tmp_path: Path, monkeypatch):
    import src.core.few_shot_manager as fsm_module
    from src.infrastructure.models import ModelClass, SupportShot

    fake_base = tmp_path / "repo"
    (fake_base / "working" / "data").mkdir(parents=True, exist_ok=True)
    (fake_base / "working" / "embeddings").mkdir(parents=True, exist_ok=True)
    (fake_base / "working" / "data" / "verified_signs_cache.json").write_text(
        json.dumps(
            {
                f"cand-{i}": {
                    "sign_code": "P.131a",
                    "name_en": "No parking",
                    "name_vi": "Cấm đỗ xe",
                    "s3_key": f"stm-sign-crops/candidates/new-{i}.jpg",
                }
                for i in range(1, 6)
            }
        ),
        encoding="utf-8",
    )

    cfg = MagicMock()
    cfg.classifier_prompt_template = "a photo of a {} traffic sign."
    cfg.get.return_value = {}
    manager = FewShotSupportManager(config=cfg)

    monkeypatch.setattr(fsm_module, "sync_verified_candidates_from_backend", lambda: 5)
    monkeypatch.setattr(
        fsm_module,
        "fetch_catalog_support_shots_from_backend",
        lambda: {
            "P.131a": [
                {"s3_key": f"support_shots/P.131a/pinned_{i}.jpg", "role": "MEDOID", "is_pinned": True}
                for i in range(1, 13)
            ]
        },
    )
    monkeypatch.setattr(fsm_module, "compute_embedding_from_s3_key", lambda sk: np.ones(8, dtype=np.float32))
    monkeypatch.setattr(fsm_module.minio_client, "list_bucket_keys", lambda bucket: None)
    monkeypatch.setattr(
        fsm_module.evaluator,
        "evaluate_and_persist",
        lambda **kwargs: {"top1_accuracy": 71.0, "top5_accuracy": 86.0, "macro_f1": 0.70, "latency_ms": 0.01},
    )
    monkeypatch.setattr(fsm_module.evaluator, "get_metrics_for_model", lambda **kwargs: [])

    v0 = np.array([1.0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    saved_objects = []

    class FakeQuery:
        def filter(self, *args, **kwargs):
            return self

        def order_by(self, *args, **kwargs):
            return self

        def first(self):
            return SimpleNamespace(id=5, version_tag="classifier-v2.1")

        def update(self, *args, **kwargs):
            return 1

    class FakeSession:
        def __init__(self, engine):
            self._next_id = 300

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def query(self, model):
            return FakeQuery()

        def execute(self, stmt):
            sql = str(stmt)
            res = MagicMock()
            if "FROM model_versions" in sql:
                res.all.return_value = [("classifier-v2.1",)]
            elif "FROM model_classes" in sql and "text_embeddings" not in sql and "support_shots" not in sql:
                res.fetchall.return_value = [(10, 0, "P.131a", "No parking")]
            elif "FROM candidate_embeddings" in sql:
                res.fetchall.return_value = [
                    (f"cand-{i}", np.roll(v0, i % 8).tolist(), f"stm-sign-crops/candidates/new-{i}.jpg")
                    for i in range(1, 6)
                ]
            elif "FROM support_shots" in sql:
                res.fetchall.return_value = [(0, "ANCHOR", v0.tolist(), "support_shots/P.131a/anchor_1.jpg")]
            elif "FROM text_embeddings" in sql:
                res.fetchall.return_value = [(0, v0.tolist())]
            else:
                res.fetchall.return_value = []
            return res

        def add(self, obj):
            if getattr(obj, "id", None) is None:
                obj.id = self._next_id
                self._next_id += 1
            saved_objects.append(obj)

        def flush(self):
            return None

        def commit(self):
            return None

    monkeypatch.setattr(fsm_module, "Session", FakeSession)
    monkeypatch.setattr(fsm_module, "Path", lambda *args: fake_base / "src" / "core" / "few_shot_manager.py")

    res = manager.rebuild_classifier_from_verified_candidates(version_tag="classifier-v2.5")
    assert res["status"] == "SUCCESS"
    medoid_keys = [o.s3_key for o in saved_objects if isinstance(o, SupportShot) and o.role == "MEDOID"]
    assert medoid_keys == [f"support_shots/P.131a/pinned_{i}.jpg" for i in range(1, 13)]


def test_ai_fs_14_rebuild_keeps_16_catalog_medoids_when_zero_anchors(tmp_path: Path, monkeypatch):
    import src.core.few_shot_manager as fsm_module
    from src.infrastructure.models import ModelClass, SupportShot

    fake_base = tmp_path / "repo"
    (fake_base / "working" / "data").mkdir(parents=True, exist_ok=True)
    (fake_base / "working" / "embeddings").mkdir(parents=True, exist_ok=True)
    (fake_base / "working" / "data" / "verified_signs_cache.json").write_text("{}", encoding="utf-8")

    cfg = MagicMock()
    cfg.classifier_prompt_template = "a photo of a {} traffic sign."
    cfg.get.return_value = {}
    manager = FewShotSupportManager(config=cfg)

    monkeypatch.setattr(fsm_module, "sync_verified_candidates_from_backend", lambda: {"synced": True})
    monkeypatch.setattr(
        fsm_module,
        "fetch_catalog_support_shots_from_backend",
        lambda: {
            "W.241": [
                {
                    "s3_key": f"stm-sign-crops/catalog/support-shots/W.241-{i}.jpg",
                    "role": "MEDOID",
                    "is_pinned": False,
                    "name_en": "Traffic Congestion",
                    "name_vi": "Ùn tắc giao thông",
                }
                for i in range(1, 17)
            ]
        },
    )
    monkeypatch.setattr(
        fsm_module,
        "compute_embedding_from_s3_key",
        lambda sk: np.eye(8, dtype=np.float32)[hash(sk) % 8],
    )
    monkeypatch.setattr(fsm_module.minio_client, "list_bucket_keys", lambda bucket: None)
    monkeypatch.setattr(
        fsm_module.evaluator,
        "evaluate_and_persist",
        lambda **kwargs: {"top1_accuracy": 71.0, "top5_accuracy": 86.0, "macro_f1": 0.70, "latency_ms": 0.01},
    )
    monkeypatch.setattr(fsm_module.evaluator, "get_metrics_for_model", lambda **kwargs: [])

    class FakeClassifier:
        def _encode_prompts(self, prompts):
            return torch.ones((len(prompts), 8), dtype=torch.float32)

    import src.core.model_manager as mm_module

    monkeypatch.setattr(mm_module.model_manager, "get_classifier", lambda: FakeClassifier())

    v0 = np.array([1.0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    saved_objects = []

    class FakeQuery:
        def filter(self, *args, **kwargs):
            return self

        def order_by(self, *args, **kwargs):
            return self

        def first(self):
            return SimpleNamespace(id=5, version_tag="classifier-v2.1")

        def update(self, *args, **kwargs):
            return 1

    class FakeSession:
        def __init__(self, engine):
            self._next_id = 400

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def query(self, model):
            return FakeQuery()

        def execute(self, stmt):
            sql = str(stmt)
            res = MagicMock()
            if "FROM model_versions" in sql:
                res.all.return_value = [("classifier-v2.1",)]
            elif "FROM model_classes" in sql and "text_embeddings" not in sql and "support_shots" not in sql:
                res.fetchall.return_value = [(10, 0, "P.102", "No entry")]
            elif "FROM candidate_embeddings" in sql:
                res.fetchall.return_value = []
            elif "FROM support_shots" in sql:
                res.fetchall.return_value = [(0, "ANCHOR", v0.tolist(), "support_shots/P.102/sample_01.jpg")]
            elif "FROM text_embeddings" in sql:
                res.fetchall.return_value = [(0, v0.tolist())]
            else:
                res.fetchall.return_value = []
            return res

        def add(self, obj):
            if getattr(obj, "id", None) is None:
                obj.id = self._next_id
                self._next_id += 1
            saved_objects.append(obj)

        def flush(self):
            return None

        def commit(self):
            return None

    monkeypatch.setattr(fsm_module, "Session", FakeSession)
    monkeypatch.setattr(fsm_module, "Path", lambda *args: fake_base / "src" / "core" / "few_shot_manager.py")

    res = manager.rebuild_classifier_from_verified_candidates(version_tag="classifier-v2.6")
    assert res["status"] == "SUCCESS"
    saved_classes = {o.id: o.sign_code for o in saved_objects if isinstance(o, ModelClass)}
    w241_shots = [
        o for o in saved_objects if isinstance(o, SupportShot) and saved_classes[o.class_id] == "W.241"
    ]
    assert len(w241_shots) == 16


def test_ai_fs_15_sync_support_shots_to_backend_and_deploy_hook(tmp_path: Path, monkeypatch):
    import src.core.backend_sync as bs_module
    import src.core.few_shot_manager as fsm_module
    import src.core.model_manager as mm_module
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api.v1.routes.classifier import router as classifier_router

    captured_calls: List[Dict[str, Any]] = []

    class FakeResp:
        def __init__(self, status_code: int, payload: Dict[str, Any]):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    def fake_post(url, headers=None, json=None, timeout=None):
        captured_calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return FakeResp(201, {"syncedClasses": len(json["classes"]), "insertedCount": 2})

    monkeypatch.setattr(bs_module.settings, "BACKEND_API_URL", "https://api.example.test")
    monkeypatch.setattr(bs_module.settings, "INTERNAL_API_TOKEN", "sec-tok")
    monkeypatch.setattr(bs_module.requests, "post", fake_post)
    monkeypatch.setattr(
        bs_module.minio_client,
        "build_public_url",
        lambda sk: f"https://s3.example.test/{sk.lstrip('/')}",
    )

    class FakeQuery:
        def filter(self, *args, **kwargs):
            return self

        def order_by(self, *args, **kwargs):
            return self

        def first(self):
            return SimpleNamespace(id=42, version_tag="classifier-v2.2")

    class FakeSession:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def query(self, model):
            return FakeQuery()

        def execute(self, stmt):
            res = MagicMock()
            res.fetchall.return_value = [
                ("P.102", "ANCHOR", "support_shots/P.102/sample_01.jpg"),
                ("P.102", "MEDOID", "stm-sign-crops/candidates/c1.jpg"),
            ]
            return res

    monkeypatch.setattr(bs_module, "Session", FakeSession)

    out = bs_module.sync_classifier_support_shots_to_backend(replace_unpinned=False)
    assert out["synced"] is True
    assert out["insertedCount"] == 2
    assert captured_calls[0]["url"] == "https://api.example.test/api/v1/catalog/internal/support-shots/sync"
    assert captured_calls[0]["headers"] == {"x-internal-token": "sec-tok"}
    assert captured_calls[0]["json"]["replaceUnpinned"] is False
    assert captured_calls[0]["json"]["classes"][0]["shots"] == [
        {"imageUrl": "https://s3.example.test/support_shots/P.102/sample_01.jpg", "role": "ANCHOR"},
        {"imageUrl": "https://s3.example.test/stm-sign-crops/candidates/c1.jpg", "role": "MEDOID"},
    ]

    monkeypatch.setattr(
        bs_module.requests,
        "post",
        lambda *args, **kwargs: FakeResp(500, {"message": "boom"}),
    )
    err_out = bs_module.sync_classifier_support_shots_to_backend(replace_unpinned=True)
    assert err_out["synced"] is False
    assert err_out["status_code"] == 500

    manager = FewShotSupportManager(config=MagicMock())
    monkeypatch.setattr(
        manager,
        "load_timo_weights_for_version",
        lambda vid: (torch.zeros((8, 2)), torch.zeros(2), "classifier-v2.2"),
    )

    class DeployQuery:
        def filter(self, *args, **kwargs):
            return self

        def first(self):
            return SimpleNamespace(id=42, version_tag="classifier-v2.2", is_active=False)

        def update(self, *args, **kwargs):
            return 1

    class DeploySession:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def query(self, model):
            return DeployQuery()

        def commit(self):
            return None

    monkeypatch.setattr(fsm_module, "Session", DeploySession)
    monkeypatch.setattr(fsm_module.class_manager, "load_classes", lambda: None)
    monkeypatch.setattr(mm_module.model_manager, "get_classifier", lambda: None)
    deploy_sync_calls = []
    monkeypatch.setattr(
        fsm_module,
        "sync_classifier_support_shots_to_backend",
        lambda **kwargs: deploy_sync_calls.append(kwargs) or {"synced": True, "insertedCount": 5},
    )
    fake_base = tmp_path / "deploy_repo"
    (fake_base / "src" / "core").mkdir(parents=True)
    monkeypatch.setattr(fsm_module, "Path", lambda *args: fake_base / "src" / "core" / "few_shot_manager.py")

    deploy_res = manager.deploy_classifier_version(42)
    assert deploy_res["backend_sync"] == {"synced": True, "insertedCount": 5}
    assert deploy_sync_calls == [{"version_id": 42, "replace_unpinned": True}]

    app = FastAPI()
    app.include_router(classifier_router, prefix="/api/v1/classifier")
    client = TestClient(app)

    import src.api.v1.routes.classifier as clf_route_mod

    monkeypatch.setattr(
        clf_route_mod,
        "sync_classifier_support_shots_to_backend",
        lambda replace_unpinned=False: {"synced": True, "replaceUnpinned": replace_unpinned, "insertedCount": 10},
    )
    route_res = client.post("/api/v1/classifier/active/support-shots/sync-backend?replace_unpinned=false")
    assert route_res.status_code == 200
    assert route_res.json()["insertedCount"] == 10

    monkeypatch.setattr(
        clf_route_mod,
        "sync_classifier_support_shots_to_backend",
        lambda replace_unpinned=False: {"synced": False, "reason": "upstream_down"},
    )
    err_route = client.post("/api/v1/classifier/active/support-shots/sync-backend")
    assert err_route.status_code == 502


def test_ai_fs_19_min_shots_per_class_gates_new_classes_and_validates_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api.v1.routes.config import router as config_router

    manager = FewShotSupportManager()
    manager.config = SimpleNamespace(
        classifier_prompt_template="a photo of a {} traffic sign.",
        get=lambda key, default=None: default,
    )
    assert manager.get_support_config()["min_shots_per_class"] == 8

    with pytest.raises(ValueError, match="cannot exceed shots_per_class"):
        manager.rebuild_classifier_from_verified_candidates(
            version_tag="classifier-v-bad",
            min_shots_per_class=17,
            shots_per_class=16,
        )

    fake_base = tmp_path / "repo"
    (fake_base / "working" / "data").mkdir(parents=True)
    (fake_base / "working" / "embeddings").mkdir(parents=True)
    (fake_base / "configs").mkdir(parents=True)
    (fake_base / "configs" / "vietnam_traffic_sign_catalog.json").write_text("[]", encoding="utf-8")

    verified_cache = {}
    cand_rows = []
    v0 = np.zeros(8, dtype=np.float32)
    v0[0] = 1.0
    v1 = np.zeros(8, dtype=np.float32)
    v1[1] = 1.0

    for i in range(7):
        cid = f"low-{i}"
        sk = f"candidates/low_{i}.jpg"
        verified_cache[cid] = {"sign_code": "W.LOW", "name_en": "Low", "name_vi": "Thap", "s3_key": sk}
        cand_rows.append((cid, v1.tolist(), sk))
    for i in range(8):
        cid = f"ok-{i}"
        sk = f"candidates/ok_{i}.jpg"
        verified_cache[cid] = {"sign_code": "W.OK", "name_en": "Ok", "name_vi": "Du", "s3_key": sk}
        cand_rows.append((cid, v1.tolist(), sk))

    (fake_base / "working" / "data" / "verified_signs_cache.json").write_text(
        json.dumps(verified_cache),
        encoding="utf-8",
    )

    monkeypatch.setattr(fsm_module, "sync_verified_candidates_from_backend", lambda: {"synced": True})
    monkeypatch.setattr(fsm_module, "fetch_catalog_support_shots_from_backend", lambda: {})
    monkeypatch.setattr(fsm_module.minio_client, "list_bucket_keys", lambda bucket: None)
    monkeypatch.setattr(
        fsm_module.evaluator,
        "evaluate_and_persist",
        lambda **kwargs: {"top1_accuracy": 90.0, "top5_accuracy": 99.0, "macro_f1": 0.9, "latency_ms": 1.0},
    )
    monkeypatch.setattr(fsm_module.evaluator, "get_metrics_for_model", lambda **kwargs: [])

    class FakeClassifier:
        def _encode_prompts(self, prompts: List[str]) -> torch.Tensor:
            return torch.ones((len(prompts), 8), dtype=torch.float32)

    monkeypatch.setattr(mm_module.model_manager, "get_classifier", lambda: FakeClassifier())

    saved_objects: List[Any] = []

    class FakeQuery:
        def __init__(self, result):
            self._result = result

        def filter(self, *args, **kwargs):
            return self

        def order_by(self, *args, **kwargs):
            return self

        def first(self):
            return self._result

        def update(self, *args, **kwargs):
            return 1

    class FakeSession:
        def __init__(self, engine):
            self._next_id = 100

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def query(self, model):
            return FakeQuery(SimpleNamespace(id=2, version_tag="mobileclip_s2"))

        def execute(self, stmt):
            sql_text = str(stmt)
            res = MagicMock()
            if "FROM model_versions" in sql_text:
                res.all.return_value = [("mobileclip_s2",)]
            elif "FROM model_classes" in sql_text and "text_embeddings" not in sql_text and "support_shots" not in sql_text:
                res.fetchall.return_value = [(10, 0, "P.102", "No entry")]
            elif "FROM candidate_embeddings" in sql_text:
                res.fetchall.return_value = cand_rows
            elif "FROM support_shots" in sql_text:
                res.fetchall.return_value = [(0, "ANCHOR", v0.tolist(), "baseline/p102.jpg")]
            elif "FROM text_embeddings" in sql_text:
                res.fetchall.return_value = [(0, v0.tolist())]
            else:
                res.fetchall.return_value = []
            return res

        def add(self, obj):
            if getattr(obj, "id", None) is None:
                obj.id = self._next_id
                self._next_id += 1
            saved_objects.append(obj)

        def flush(self):
            return None

        def commit(self):
            return None

    monkeypatch.setattr(fsm_module, "Session", FakeSession)
    monkeypatch.setattr(fsm_module, "Path", lambda *args: fake_base / "src" / "core" / "few_shot_manager.py")

    res = manager.rebuild_classifier_from_verified_candidates(version_tag="classifier-v2.20")
    assert res["status"] == "SUCCESS"
    saved_codes = [o.sign_code for o in saved_objects if isinstance(o, ModelClass)]
    assert saved_codes == ["P.102", "W.OK"]

    saved_objects.clear()
    res_forced = manager.rebuild_classifier_from_verified_candidates(
        version_tag="classifier-v2.21",
        force=True,
    )
    assert res_forced["status"] == "SUCCESS"
    forced_codes = [o.sign_code for o in saved_objects if isinstance(o, ModelClass)]
    assert forced_codes == ["P.102", "W.LOW", "W.OK"]

    app = FastAPI()
    app.include_router(config_router, prefix="/api/v1/config")
    client = TestClient(app)
    bad_cfg = client.patch("/api/v1/config/few_shot_support", json={"min_shots_per_class": 20})
    assert bad_cfg.status_code == 400






