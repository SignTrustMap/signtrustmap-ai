import gc
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
try:
    import tensorrt as trt
except ImportError:
    trt = None
from loguru import logger
import clip
import open_clip
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.core.config import settings
from src.core.class_manager import class_manager
from src.core.config_manager import config_manager
from src.core.few_shot_manager import few_shot_manager
from src.infrastructure.db import sync_engine
from src.infrastructure.minio_client import minio_client
from src.infrastructure.models import TextEmbedding, ModelClass, ModelVersion


class TensorRTVisualRunner:
    def __init__(self, engine_path: str, device: str = "cuda:0"):
        if trt is None:
            raise RuntimeError(
                "TensorRT is not installed in this environment. "
                "Cannot load TensorRT engine (.engine). Use a .pt or ONNX model, or install tensorrt."
            )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.device = torch.device(device)
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine from {engine_path}")
        self.context = self.engine.create_execution_context()

    def encode_image(self, batch_tensor: torch.Tensor) -> torch.Tensor:
        if not batch_tensor.is_cuda:
            batch_tensor = batch_tensor.to(self.device)
        batch_tensor = batch_tensor.contiguous()

        batch_size = batch_tensor.shape[0]
        if batch_size == 1:
            output_tensor = torch.empty((1, 512), dtype=torch.float32, device=self.device)
            bindings = [batch_tensor.data_ptr(), output_tensor.data_ptr()]
            self.context.execute_v2(bindings)
            return output_tensor / torch.clamp(output_tensor.norm(dim=-1, keepdim=True), min=1e-8)

        outputs = []
        for i in range(batch_size):
            single_input = batch_tensor[i : i + 1].contiguous()
            out_i = torch.empty((1, 512), dtype=torch.float32, device=self.device)
            bindings = [single_input.data_ptr(), out_i.data_ptr()]
            self.context.execute_v2(bindings)
            outputs.append(out_i)
        output_tensor = torch.cat(outputs, dim=0)
        return output_tensor / torch.clamp(output_tensor.norm(dim=-1, keepdim=True), min=1e-8)


class SignClassifier:
    def __init__(
        self,
        weights_path: Optional[str] = None,
        prompt_template: Optional[str] = None,
        device: Optional[Union[int, str]] = None,
    ):
        self.device = self._resolve_device(device)
        self.prompt_template = prompt_template or settings.CLASSIFIER_PROMPT_TEMPLATE
        self.weights_path = self._resolve_weights_path(weights_path)
        self.temperature = float(config_manager.classifier_temperature)
        self._is_mobileclip = False
        self._tokenizer = None
        self._class_map = class_manager.get_classes_map()
        self._class_ids = sorted(self._class_map.keys())

        logger.info(f"Loading SignClassifier on {self.device} ({self.weights_path})")
        self.model, self.preprocess = self._load_model(self.weights_path)
        self.text_features = self._load_or_build_text_features(self.prompt_template)
        self.timo_weights, self.timo_bias = self._load_or_build_timo_classifier()
        logger.info(f"SignClassifier initialized ({len(self._class_ids)} classes, timo_weights shape={self.timo_weights.shape}, timo_bias shape={self.timo_bias.shape}).")

    def _resolve_device(self, device: Optional[Union[int, str]]) -> str:
        if device is not None:
            if isinstance(device, int):
                return f"cuda:{device}" if torch.cuda.is_available() else "cpu"
            return str(device)
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def _normalize_name(name: str) -> Tuple[str, str]:
        clean = os.path.basename(name).strip()
        clip_name = clean.removesuffix(".pt").removesuffix(".engine").removesuffix(".onnx").replace("-", "/")
        file_name = f"{clip_name.replace('/', '-')}.pt"
        return clip_name, file_name

    def _resolve_weights_path(self, weights_path: Optional[str]) -> str:
        base_dir = Path(__file__).resolve().parent.parent.parent
        classifiers_dir = base_dir / "weights" / "classifiers"
        classifiers_dir.mkdir(parents=True, exist_ok=True)

        if weights_path is None:
            if settings.CLASSIFIER_S3_KEY:
                model_filename = os.path.basename(settings.CLASSIFIER_S3_KEY)
                local_path = classifiers_dir / model_filename
                if not local_path.exists():
                    logger.info(f"Downloading classifier '{model_filename}' from MinIO...")
                    success = minio_client.download_file(
                        settings.MINIO_BUCKET,
                        settings.CLASSIFIER_S3_KEY,
                        str(local_path),
                    )
                    if not success:
                        logger.warning(f"Failed MinIO download for '{settings.CLASSIFIER_S3_KEY}'. Falling back to local default.")
                        fallback_path = base_dir / (settings.FALLBACK_CLASSIFIER_PATH or "weights/classifiers/mobileclip_s2.engine")
                        weights_path = str(fallback_path)
                    else:
                        weights_path = str(local_path)
                else:
                    weights_path = str(local_path)
            else:
                fallback_path = base_dir / (settings.FALLBACK_CLASSIFIER_PATH or "weights/classifiers/mobileclip_s2.engine")
                weights_path = str(fallback_path)

        target_path = Path(weights_path)
        if target_path.is_file():
            return str(target_path.resolve())

        clean_clip_name, clean_file_name = self._normalize_name(weights_path)
        local_file = classifiers_dir / clean_file_name
        if local_file.is_file():
            return str(local_file.resolve())

        if "mobileclip" in weights_path.lower():
            return weights_path

        if clean_clip_name in clip.available_models():
            logger.info(f"Downloading CLIP model '{clean_clip_name}'...")
            clip.load(clean_clip_name, device="cpu", download_root=str(classifiers_dir))
            if local_file.is_file():
                return str(local_file.resolve())
            return clean_clip_name

        raise FileNotFoundError(f"Classifier weights '{weights_path}' not found in {classifiers_dir}")

    def _load_model(self, weights_path: str):
        base_dir = Path(__file__).resolve().parent.parent.parent
        download_root = str(base_dir / "weights" / "classifiers")

        if weights_path.endswith(".engine"):
            self._is_mobileclip = "mobileclip" in weights_path.lower()
            img_size = 256 if self._is_mobileclip else 224
            preprocess = transforms.Compose([
                transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)) if self._is_mobileclip else transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
            ])
            runner = TensorRTVisualRunner(weights_path, device=self.device)
            return runner, preprocess

        if "mobileclip" in weights_path.lower():
            self._is_mobileclip = True
            arch = "MobileCLIP-S2"
            if "s0" in weights_path.lower():
                arch = "MobileCLIP-S0"
            elif "s1" in weights_path.lower():
                arch = "MobileCLIP-S1"
            elif "s2" in weights_path.lower():
                arch = "MobileCLIP-S2"
            elif "b" in weights_path.lower():
                arch = "MobileCLIP-B"

            model, _, _ = open_clip.create_model_and_transforms(
                arch,
                pretrained=weights_path if os.path.isfile(weights_path) else "datacompdr",
                device=self.device,
            )
            model.eval()
            self._tokenizer = open_clip.get_tokenizer(arch)
            preprocess = transforms.Compose([
                transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
            ])
            return model, preprocess

        self._is_mobileclip = False
        self._tokenizer = None

        if os.path.isfile(weights_path):
            model, preprocess = clip.load(weights_path, device=self.device)
            model.eval()
            return model, preprocess

        clip_name, _ = self._normalize_name(weights_path)
        model, preprocess = clip.load(clip_name, device=self.device, download_root=download_root)
        model.eval()
        return model, preprocess

    def _get_embedding_cache_path(self) -> Path:
        base_dir = Path(__file__).resolve().parent.parent.parent
        cache_dir = base_dir / "working" / "embeddings"
        cache_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(self.weights_path).stem.replace("/", "-")
        return cache_dir / f"text_embeddings_{stem}.pt"

    def _get_timo_cache_path(self) -> Path:
        base_dir = Path(__file__).resolve().parent.parent.parent
        cache_dir = base_dir / "working" / "embeddings"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / "timo.pt"

    def _get_active_classifier_model_id(self) -> int:
        try:
            with Session(sync_engine) as session:
                active = (
                    session.query(ModelVersion.id)
                    .filter(ModelVersion.model_type == "CLASSIFIER", ModelVersion.is_active == True)
                    .order_by(ModelVersion.id.desc())
                    .first()
                )
                if active:
                    return int(active[0])
        except Exception as e:
            logger.warning(f"Could not resolve active classifier model_id: {e}")
        return 2

    def reload_classes(self) -> None:
        class_manager.load_classes()
        self._class_map = class_manager.get_classes_map()
        self._class_ids = sorted(self._class_map.keys())

    def _is_timo_cache_valid(self, cache_path: Path) -> bool:
        if not cache_path.exists():
            return False
        try:
            ckpt = torch.load(cache_path, map_location="cpu")
            if not (isinstance(ckpt, dict) and "weights" in ckpt and "bias" in ckpt):
                return False
            w = ckpt["weights"]
            if w.shape[1] != len(self._class_ids):
                return False
            meta = ckpt.get("meta")
            if not meta:
                return False
            active_model_id = self._get_active_classifier_model_id()
            if meta.get("model_id") != active_model_id:
                logger.info(f"TIMO cache model_id ({meta.get('model_id')}) differs from active ({active_model_id}). Invalidation triggered.")
                return False
            db_meta = few_shot_manager.get_support_shots_metadata(model_id=active_model_id)
            if db_meta["sample_count"] > 0:
                if meta.get("sample_count") != db_meta["sample_count"] or meta.get("max_id") != db_meta["max_id"]:
                    logger.info("TIMO cache metadata differs from database. Invalidation triggered.")
                    return False
            return True
        except Exception as e:
            logger.warning(f"Failed verifying TIMO cache validity: {e}")
            return False

    def _load_or_build_timo_classifier(self) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_path = self._get_timo_cache_path()
        if self._is_timo_cache_valid(cache_path):
            try:
                logger.info(f"Loading valid TIMO classifier weights from {cache_path}")
                ckpt = torch.load(cache_path, map_location=self.device)
                w = ckpt["weights"].to(device=self.device, dtype=torch.float32)
                b = ckpt["bias"].to(device=self.device, dtype=torch.float32)
                return w, b
            except Exception as e:
                logger.warning(f"Failed to load TIMO classifier weights from {cache_path}: {e}")

        active_model_id = self._get_active_classifier_model_id()
        logger.info(f"Building TIMO classifier from database support (model_id={active_model_id})...")
        try:
            built_path = few_shot_manager.build_and_save_timo_classifier(
                output_path=str(cache_path),
                device=self.device,
                model_id=active_model_id,
            )
            ckpt = torch.load(built_path, map_location=self.device)
            return ckpt["weights"].to(device=self.device, dtype=torch.float32), ckpt["bias"].to(device=self.device, dtype=torch.float32)
        except Exception as e:
            logger.warning(f"Failed to build TIMO classifier: {e}. Falling back to zero-shot CLIP baseline.")
            t_norm = self.text_features / torch.clamp(self.text_features.norm(dim=-1, keepdim=True), min=1e-8)
            w_fallback = 250.0 * t_norm.t().to(device=self.device, dtype=torch.float32)
            b_fallback = torch.zeros(len(self._class_ids), device=self.device, dtype=torch.float32)
            return w_fallback, b_fallback

    def get_timo_parameters(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.timo_weights, self.timo_bias

    def hot_reload_timo(
        self,
        timo_weights: torch.Tensor,
        timo_bias: torch.Tensor,
        model_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_path = self._get_timo_cache_path()
        self.reload_classes()
        self.timo_weights = timo_weights.to(device=self.device, dtype=torch.float32)
        self.timo_bias = timo_bias.to(device=self.device, dtype=torch.float32)
        active_model_id = model_id if model_id is not None else self._get_active_classifier_model_id()
        meta_info = few_shot_manager.get_support_shots_metadata(model_id=active_model_id)
        meta_info["num_classes"] = int(self.timo_weights.shape[1])
        try:
            torch.save(
                {"weights": self.timo_weights.cpu(), "bias": self.timo_bias.cpu(), "meta": meta_info},
                cache_path,
            )
            logger.info(f"Updated and saved TIMO classifier to {cache_path} (model_id={active_model_id}, num_classes={meta_info['num_classes']})")
        except Exception as e:
            logger.error(f"Failed to persist TIMO classifier to {cache_path}: {e}")
        return self.timo_weights, self.timo_bias

    @property
    def prototypes(self) -> torch.Tensor:
        return self.timo_weights.t()

    def rebuild_prototypes(self, prototypes_tensor: torch.Tensor) -> torch.Tensor:
        logger.warning("rebuild_prototypes is deprecated, redirecting to hot_reload_timo")
        w = prototypes_tensor.t().to(device=self.device, dtype=torch.float32)
        b = torch.zeros(w.shape[1], device=self.device, dtype=torch.float32)
        self.hot_reload_timo(w, b)
        return self.prototypes

    def _encode_prompts(self, prompts: List[str]) -> torch.Tensor:
        features_list = []
        batch_size = 32

        has_text_encoder = hasattr(self.model, "encode_text") and (
            (self._is_mobileclip and hasattr(self.model, "text"))
            or (not self._is_mobileclip and hasattr(self.model, "token_embedding"))
        )

        if has_text_encoder:

            if self._is_mobileclip and self._tokenizer is not None:
                text_tokens = self._tokenizer(prompts)
            else:
                text_tokens = clip.tokenize(prompts)

            with torch.inference_mode():
                for i in range(0, len(text_tokens), batch_size):
                    chunk_tokens = text_tokens[i : i + batch_size].to(self.device)
                    chunk_feats = self.model.encode_text(chunk_tokens)
                    chunk_feats = chunk_feats / chunk_feats.norm(dim=-1, keepdim=True)
                    features_list.append(chunk_feats)
                return torch.cat(features_list, dim=0)

        logger.info("Instantiating temporary text encoder to compute prompt embeddings...")
        base_dir = Path(__file__).resolve().parent.parent.parent
        classifiers_dir = base_dir / "weights" / "classifiers"

        if self._is_mobileclip:
            arch = "MobileCLIP-S2"
            if "s0" in self.weights_path.lower():
                arch = "MobileCLIP-S0"
            elif "s1" in self.weights_path.lower():
                arch = "MobileCLIP-S1"
            elif "s2" in self.weights_path.lower():
                arch = "MobileCLIP-S2"
            elif "b" in self.weights_path.lower():
                arch = "MobileCLIP-B"

            stem = Path(self.weights_path).stem
            local_pt = classifiers_dir / f"{stem}.pt"
            fallback_pt = classifiers_dir / "mobileclip_s2.pt"
            pretrained_target = (
                str(local_pt)
                if local_pt.is_file()
                else (str(fallback_pt) if fallback_pt.is_file() else "datacompdr")
            )

            temp_model, _, _ = open_clip.create_model_and_transforms(
                arch,
                pretrained=pretrained_target,
                device=self.device,
            )
            temp_model.eval()
            tokenizer = open_clip.get_tokenizer(arch)
            text_tokens = tokenizer(prompts)

            with torch.inference_mode():
                for i in range(0, len(text_tokens), batch_size):
                    chunk_tokens = text_tokens[i : i + batch_size].to(self.device)
                    chunk_feats = temp_model.encode_text(chunk_tokens)
                    chunk_feats = chunk_feats / chunk_feats.norm(dim=-1, keepdim=True)
                    features_list.append(chunk_feats)

            del temp_model
        else:
            clean_clip_name, clean_file_name = self._normalize_name(self.weights_path)
            local_clip_pt = classifiers_dir / clean_file_name
            target_clip = str(local_clip_pt) if local_clip_pt.is_file() else clean_clip_name
            temp_model, _ = clip.load(target_clip, device=self.device)
            temp_model.eval()
            text_tokens = clip.tokenize(prompts)

            with torch.inference_mode():
                for i in range(0, len(text_tokens), batch_size):
                    chunk_tokens = text_tokens[i : i + batch_size].to(self.device)
                    chunk_feats = temp_model.encode_text(chunk_tokens)
                    chunk_feats = chunk_feats / chunk_feats.norm(dim=-1, keepdim=True)
                    features_list.append(chunk_feats)

            del temp_model


        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

        return torch.cat(features_list, dim=0)

    def _save_text_embeddings_to_db(self, text_features: torch.Tensor, model_id: Optional[int] = None) -> None:
        target_model_id = model_id if model_id is not None else self._get_active_classifier_model_id()
        try:
            feats_np = text_features.cpu().float().numpy()
            with Session(sync_engine) as session:
                stmt_map = select(ModelClass.class_index, ModelClass.id).where(ModelClass.model_id == target_model_id)
                class_map = {row[0]: row[1] for row in session.execute(stmt_map).fetchall()}
                for idx in range(len(feats_np)):
                    if idx in class_map:
                        cid = class_map[idx]
                        existing = session.query(TextEmbedding).filter_by(model_id=target_model_id, class_id=cid).first()
                        if existing:
                            existing.embedding = feats_np[idx]
                        else:
                            session.add(TextEmbedding(model_id=target_model_id, class_id=cid, embedding=feats_np[idx]))
                session.commit()
            logger.info("Persisted text embeddings to AI database.")
        except Exception as e:
            logger.error(f"Failed to persist text embeddings to database: {e}")

    def _load_or_build_text_features(self, prompt_template: str) -> torch.Tensor:
        self._class_map = class_manager.get_classes_map()
        self._class_ids = sorted(self._class_map.keys())
        expected_count = len(self._class_ids)
        active_model_id = self._get_active_classifier_model_id()

        try:
            with Session(sync_engine) as session:
                stmt = (
                    select(ModelClass.class_index, TextEmbedding.embedding)
                    .join(ModelClass, TextEmbedding.class_id == ModelClass.id)
                    .where(TextEmbedding.model_id == active_model_id)
                    .order_by(ModelClass.class_index)
                )
                rows = session.execute(stmt).fetchall()
                if len(rows) == expected_count and expected_count > 0:
                    logger.debug(f"Loaded {len(rows)} text embeddings from database (model_id={active_model_id})")
                    embs = [np.array(r[1], dtype=np.float32) for r in rows]
                    text_features = torch.tensor(np.array(embs), dtype=torch.float32, device=self.device)
                    try:
                        cache_path = self._get_embedding_cache_path()
                        torch.save(text_features.cpu(), cache_path)
                    except Exception as e:
                        logger.warning(f"Could not persist text embeddings cache: {e}")
                    self._prune_text_encoder()
                    return text_features
        except Exception as e:
            logger.warning(f"Could not load text embeddings from database: {e}")

        cache_path = self._get_embedding_cache_path()
        if not cache_path.exists():
            base_dir = Path(__file__).resolve().parent.parent.parent
            stem = Path(self.weights_path).stem.replace("/", "-")
            legacy_path = base_dir / "weights" / "embeddings" / f"text_embeddings_{stem}.pt"
            if legacy_path.exists():
                cache_path = legacy_path
        if cache_path.exists():
            try:
                logger.debug(f"Loading text embeddings from fallback cache: {cache_path}")
                text_features = torch.load(cache_path, map_location=self.device)
                if isinstance(text_features, torch.Tensor) and text_features.shape[0] == expected_count:
                    self._save_text_embeddings_to_db(text_features)
                    self._prune_text_encoder()
                    return text_features
            except Exception as e:
                logger.warning(f"Could not load fallback cached text embeddings: {e}")

        logger.info(f"Computing text embeddings for {expected_count} classes...")
        prompts = class_manager.get_prompts(template=prompt_template)
        text_features = self._encode_prompts(prompts)
        self._save_text_embeddings_to_db(text_features)
        self._prune_text_encoder()
        return text_features.to(self.device)

    def rebuild_text_features(self, template: Optional[str] = None) -> torch.Tensor:
        active_template = template or self.prompt_template
        self.prompt_template = active_template
        self._class_map = class_manager.get_classes_map()
        self._class_ids = sorted(self._class_map.keys())
        expected_count = len(self._class_ids)

        logger.info(f"Rebuilding text embeddings for {expected_count} classes (template: '{active_template}')...")
        prompts = class_manager.get_prompts(template=active_template)
        text_features = self._encode_prompts(prompts)
        self.text_features = text_features.to(self.device)
        self._save_text_embeddings_to_db(self.text_features)
        return self.text_features

    def _prune_text_encoder(self) -> None:
        try:
            if hasattr(self.model, "text"):
                del self.model.text
            if hasattr(self.model, "transformer"):
                del self.model.transformer
            if hasattr(self.model, "token_embedding"):
                del self.model.token_embedding
            if hasattr(self.model, "positional_embedding"):
                del self.model.positional_embedding
            if hasattr(self.model, "ln_final"):
                del self.model.ln_final
            if hasattr(self.model, "text_projection"):
                del self.model.text_projection
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.debug("Pruned CLIP text transformer.")
        except Exception as e:
            logger.trace(f"Text encoder attributes not present: {e}")

    @staticmethod
    def crop_box(
        image: np.ndarray,
        box_xyxy: List[float],
        padding_ratio: float = 0.1,
    ) -> Optional[np.ndarray]:
        if image is None or len(box_xyxy) < 4:
            return None

        h, w = image.shape[:2]
        xmin, ymin, xmax, ymax = box_xyxy[:4]
        box_w = max(1.0, xmax - xmin)
        box_h = max(1.0, ymax - ymin)

        pad_w = box_w * padding_ratio
        pad_h = box_h * padding_ratio

        x1 = max(0, int(round(xmin - pad_w)))
        y1 = max(0, int(round(ymin - pad_h)))
        x2 = min(w, int(round(xmax + pad_w)))
        y2 = min(h, int(round(ymax + pad_h)))

        if x2 <= x1 or y2 <= y1:
            return None

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        return crop

    def _format_prediction_item(
        self,
        idx: int,
        conf: float,
        class_ids: Optional[List[int]] = None,
        class_map: Optional[Dict[int, str]] = None,
        class_metadata: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        active_ids = class_ids if class_ids is not None else self._class_ids
        active_map = class_map if class_map is not None else self._class_map
        cls_id = active_ids[idx] if idx < len(active_ids) else idx
        name = active_map.get(cls_id, f"class_{cls_id}")
        meta = (
            class_metadata.get(cls_id, {})
            if class_metadata is not None
            else class_manager.get_sign_metadata(cls_id)
        )
        return {
            "class_id": cls_id,
            "class_name": name,
            "confidence": round(conf, 4),
            "classify_confidence": round(conf, 4),
            "standard_code": meta.get("standard_code"),
            "name_vi": meta.get("name_vi"),
        }

    def classify_crop(self, crop: np.ndarray, top_k: int = 5, return_features: bool = False) -> Dict[str, Any]:
        if crop is None or crop.size == 0:
            empty_item = {
                "class_id": None,
                "class_name": "unknown",
                "confidence": 0.0,
                "classify_confidence": 0.0,
                "standard_code": None,
                "name_vi": None,
            }
            res = {
                "top1": empty_item,
                "top5": [],
                "all_predictions": [],
                "class_id": None,
                "class_name": "unknown",
                "classify_confidence": 0.0,
            }
            if return_features:
                res["visual_embedding"] = None
                res["logits"] = None
                res["probabilities"] = None
                res["predicted_class_id"] = None
            return res

        pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        img_tensor = self.preprocess(pil_img).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            image_features = self.model.encode_image(img_tensor)
            image_features = image_features / torch.clamp(image_features.norm(dim=-1, keepdim=True), min=1e-8)
            w = self.timo_weights.cpu()
            b = self.timo_bias.cpu()
            logits = image_features.cpu() @ w + b
            scaled_logits = logits / max(1e-4, self.temperature)
            probabilities = scaled_logits.softmax(dim=-1)
            num_classes = probabilities.shape[-1]
            all_values, all_indices = probabilities[0].topk(num_classes)
            k = min(top_k, num_classes)

        all_predictions = [
            self._format_prediction_item(int(all_indices[i].item()), float(all_values[i].item()))
            for i in range(num_classes)
        ]
        top5 = all_predictions[:k]
        top1 = top5[0] if top5 else {
            "class_id": None,
            "class_name": "unknown",
            "confidence": 0.0,
            "classify_confidence": 0.0,
            "standard_code": None,
            "name_vi": None,
        }

        logger.trace(f"Crop classified: {top1['class_name']} ({top1['classify_confidence']:.4f})")
        res = {
            "top1": top1,
            "top5": top5,
            "all_predictions": all_predictions,
            "class_id": top1["class_id"],
            "class_name": top1["class_name"],
            "classify_confidence": top1["classify_confidence"],
        }
        if return_features:
            res["visual_embedding"] = image_features[0].cpu().numpy()
            res["logits"] = logits[0].cpu().numpy()
            res["probabilities"] = probabilities[0].cpu().numpy()
            res["predicted_class_id"] = int(all_indices[0].item())
        return res

    def classify_crops_batch(
        self,
        crops: List[Optional[np.ndarray]],
        batch_size: int = 4,
        top_k: int = 5,
        return_features: bool = False,
        timo_weights: Optional[torch.Tensor] = None,
        timo_bias: Optional[torch.Tensor] = None,
        class_map: Optional[Dict[int, str]] = None,
        class_metadata: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        if not crops:
            return []

        empty_item = {
            "class_id": None,
            "class_name": "unknown",
            "confidence": 0.0,
            "classify_confidence": 0.0,
            "standard_code": None,
            "name_vi": None,
        }
        results: List[Dict[str, Any]] = [
            {
                "top1": empty_item,
                "top5": [],
                "all_predictions": [],
                "class_id": None,
                "class_name": "unknown",
                "classify_confidence": 0.0,
            }
            for _ in range(len(crops))
        ]
        if return_features:
            for item in results:
                item["visual_embedding"] = None
                item["logits"] = None
                item["probabilities"] = None
                item["predicted_class_id"] = None

        valid_indices = [i for i, c in enumerate(crops) if c is not None and c.size > 0]
        if not valid_indices:
            return results

        active_map = class_map if class_map is not None else self._class_map
        active_ids = sorted(active_map.keys()) if class_map is not None else self._class_ids
        w = (timo_weights if timo_weights is not None else self.timo_weights).cpu()
        b = (timo_bias if timo_bias is not None else self.timo_bias).cpu()
        if w.shape[1] != len(active_ids):
            raise ValueError(
                f"Classifier weight class count ({w.shape[1]}) does not match class_map length ({len(active_ids)})."
            )

        logger.debug(f"Classifying {len(valid_indices)} crop(s) (batch_size={batch_size})...")

        for start_idx in range(0, len(valid_indices), batch_size):
            chunk_indices = valid_indices[start_idx : start_idx + batch_size]
            tensors = []

            for idx in chunk_indices:
                crop = crops[idx]
                pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                tensors.append(self.preprocess(pil_img))

            batch_tensor = torch.stack(tensors, dim=0).to(self.device)

            with torch.inference_mode():
                image_features = self.model.encode_image(batch_tensor)
                image_features = image_features / torch.clamp(image_features.norm(dim=-1, keepdim=True), min=1e-8)
                logits = image_features.cpu() @ w + b
                scaled_logits = logits / max(1e-4, self.temperature)
                probabilities = scaled_logits.softmax(dim=-1)
                num_classes = probabilities.shape[-1]
                all_values, all_indices = probabilities.topk(num_classes, dim=-1)
                k = min(top_k, num_classes)

            for i, global_idx in enumerate(chunk_indices):
                crop_all = [
                    self._format_prediction_item(
                        int(all_indices[i][rank].item()),
                        float(all_values[i][rank].item()),
                        class_ids=active_ids,
                        class_map=active_map,
                        class_metadata=class_metadata,
                    )
                    for rank in range(num_classes)
                ]
                crop_top5 = crop_all[:k]
                crop_top1 = crop_top5[0] if crop_top5 else empty_item
                item_dict = {
                    "top1": crop_top1,
                    "top5": crop_top5,
                    "all_predictions": crop_all,
                    "class_id": crop_top1["class_id"],
                    "class_name": crop_top1["class_name"],
                    "classify_confidence": crop_top1["classify_confidence"],
                }
                if return_features:
                    item_dict["visual_embedding"] = image_features[i].cpu().numpy()
                    item_dict["logits"] = logits[i].cpu().numpy()
                    item_dict["probabilities"] = probabilities[i].cpu().numpy()
                    item_dict["predicted_class_id"] = int(all_indices[i][0].item())
                results[global_idx] = item_dict

        logger.debug(f"Batch classification complete ({len(valid_indices)} crops).")
        return results

        logger.debug(f"Batch classification complete ({len(valid_indices)} crops).")
        return results

    def unload(self) -> None:
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "text_features"):
            del self.text_features
        if hasattr(self, "timo_weights"):
            del self.timo_weights
        if hasattr(self, "timo_bias"):
            del self.timo_bias
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("SignClassifier unloaded.")
