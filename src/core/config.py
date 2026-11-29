from typing import Optional
from uuid import UUID
from pydantic_settings import BaseSettings, SettingsConfigDict


STM_CANDIDATE_NAMESPACE = UUID("a3bb189e-8bf9-3888-9912-ace4e6543002")


class Settings(BaseSettings):
    LOG_LEVEL: str = "INFO"
    LOG_TO_JSON: bool = False
    
    MINIO_ENDPOINT: Optional[str] = None
    MINIO_ACCESS_KEY: Optional[str] = None
    MINIO_SECRET_KEY: Optional[str] = None
    MINIO_SECURE: bool = False
    MINIO_OUTPUT_BUCKET: str = "stm-sign-crops"
    MINIO_CATALOG_BUCKET: str = "stm-catalog-images"
    # Compatibility alias for existing runtime configuration files.
    MINIO_BUCKET: str = "stm-sign-crops"
    BACKEND_API_URL: Optional[str] = "http://localhost:3000"
    INTERNAL_API_TOKEN: str = "stm_internal_secret_dev"
    DATABASE_URL: str = "postgresql+asyncpg://stm_ai_user:stm_ai_password@localhost:5432/signtrustmap_ai"
    SYNC_DATABASE_URL: str = "postgresql+psycopg://stm_ai_user:stm_ai_password@localhost:5432/signtrustmap_ai"
    
    DETECTOR_S3_KEY: Optional[str] = "models/detectors/yolo26n_vtsdb_mtsd_dfg.engine"
    CLASSIFIER_S3_KEY: Optional[str] = "models/classifiers/mobileclip_s2.pt"
    
    LOCAL_DETECTORS_DIR: str = "weights/detectors"
    LOCAL_CLASSIFIERS_DIR: str = "weights/classifiers"
    
    FALLBACK_DETECTOR_PATH: str = "weights/detectors/yolo26n_vtsdb_mtsd_dfg.engine"
    FALLBACK_CLASSIFIER_PATH: Optional[str] = "weights/classifiers/mobileclip_s2.engine"
    CLASSIFIER_PROMPT_TEMPLATE: str = "a photo of a {} traffic sign."
    
    HEALTH_CHECK_TIMEOUT: int = 2
    MODEL_IDLE_TIMEOUT_SECONDS: int = 7200
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
