from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from src.api.schemas.models import RebuildPhaseItem


class DetectionBoxScore(BaseModel):
    class_id: int = Field(..., description="Traffic sign class ID index", examples=[14])
    class_name: str = Field(..., description="Traffic sign class name", examples=["Speed_limit_50"])
    confidence: float = Field(..., description="Detector confidence score (0.0 - 1.0)", examples=[0.615])
    score: float = Field(..., description="Active learning score for this box", examples=[0.385])
    box_xyxy: List[float] = Field(..., description="Bounding box coordinates [xmin, ymin, xmax, ymax]", examples=[[120.5, 200.1, 180.2, 260.8]])
    candidate_id: Optional[str] = None
    acquisition_score: Optional[float] = None
    flip_count: Optional[int] = None
    flip_classes: Optional[List[int]] = None
    calibrated_entropy: Optional[float] = None
    detect_confidence: Optional[float] = None
    classify_confidence: Optional[float] = None


class SingleDetectionScoreRequest(BaseModel):
    object_name: Optional[str] = Field(None, description="Object name / path of the image in MinIO bucket", examples=["vid-task-111/sign_1.jpg"])
    s3_key: Optional[str] = Field(None, description="s3_key alias of object_name")
    strategy: Optional[str] = Field(None, description="Active learning scoring strategy", examples=["least_confidence"])
    aggregation_method: Optional[str] = Field("avg", description="Box score aggregation method (avg, max, min, sum)", examples=["avg"])
    conf_threshold: Optional[float] = Field(None, description="Detection confidence threshold", ge=0.01, le=1.0, examples=[0.6])


class SingleDetectionScoreResponse(BaseModel):
    object_name: str = Field(..., description="Object name in MinIO storage", examples=["vid-task-111/sign_1.jpg"])
    s3_key: Optional[str] = None
    score: float = Field(..., description="Aggregated active learning score for the image", examples=[0.385])
    acquisition_score: Optional[float] = None
    total_detections: int = Field(..., description="Total bounding boxes detected", examples=[1])
    detections: List[DetectionBoxScore] = Field(..., description="List of detected boxes with scores")
    strategy: str = Field(..., description="Strategy used for scoring", examples=["least_confidence"])
    aggregation_method: str = Field(..., description="Aggregation method applied", examples=["avg"])


class StrategyInfoResponse(BaseModel):
    strategies: List[str] = Field(..., description="List of supported scoring strategies", examples=[["least_confidence"]])
    aggregation_methods: List[str] = Field(..., description="List of supported aggregation methods", examples=[["avg", "max", "min", "sum"]])
    default_strategy: str = Field(..., description="Default scoring strategy configured", examples=["least_confidence"])
    default_aggregation: str = Field(..., description="Default aggregation method configured", examples=["avg"])
    default_top_k: int = Field(..., description="Default top K samples configured for batch scoring", examples=[50])


class FeedbackItem(BaseModel):
    object_name: str = Field(..., description="Object name / path in MinIO storage", examples=["vid-task-111/frame_1.jpg"])
    box_xyxy: List[float] = Field(..., description="Bounding box coordinates [xmin, ymin, xmax, ymax]", examples=[[120.0, 200.0, 180.0, 260.0]])
    evaluation: str = Field(..., description="Reviewer evaluation status: TRUE (correct), FALSE (classify error), NOT_GIVEN (detector error / not a sign)", examples=["NOT_GIVEN"])
    pred_class_id: Optional[int] = Field(None, description="Original predicted class ID", examples=[14])
    pred_class_name: Optional[str] = Field(None, description="Original predicted class name", examples=["Speed_limit_50"])
    pred_confidence: Optional[float] = Field(None, description="Original predicted confidence", examples=[0.85])
    oracle_class_id: Optional[int] = Field(None, description="Aggregated ground truth class ID (for FALSE)", examples=[15])
    oracle_class_name: Optional[str] = Field(None, description="Aggregated ground truth class name (for FALSE)", examples=["Speed_limit_60"])
    is_clip: Optional[bool] = Field(False, description="Flag indicating if the classifier was CLIP/Zero-shot")


class ALFeedbackRequest(BaseModel):
    items: List[FeedbackItem] = Field(..., description="List of feedback items from Backend Aggregator")
    auto_trigger: Optional[bool] = Field(None, description="Whether to check and trigger retrain automatically")


class DatasetCountsGroup(BaseModel):
    pending: int = Field(..., description="Pending samples for training", examples=[10])
    trained: int = Field(..., description="Trained samples count", examples=[50])


class DatasetCounts(BaseModel):
    detector: DatasetCountsGroup
    classifier: DatasetCountsGroup
    clip: DatasetCountsGroup
    total_pending: int = Field(..., description="Total pending samples", examples=[20])
    total_trained: int = Field(..., description="Total trained samples", examples=[100])
    train_history_count: int = Field(..., description="Number of past training events", examples=[3])
    store_path: str = Field(..., description="Path to persistent JSON dataset file")


class ALFeedbackResponse(BaseModel):
    total_processed: int = Field(..., description="Total items processed", examples=[5])
    detector_added: int = Field(..., description="Samples categorized to detector hard negatives (NOT_GIVEN)", examples=[2])
    classifier_added: int = Field(..., description="Samples categorized to classifier corrections (FALSE)", examples=[2])
    clip_added: int = Field(..., description="Samples categorized to CLIP staging (FALSE with is_clip=true)", examples=[1])
    correct_count: int = Field(..., description="Samples verified as correct (TRUE)", examples=[0])
    dataset_counts: DatasetCounts
    triggered_retrain: List[str] = Field(..., description="List of models where retrain was triggered", examples=[["detector"]])


class ALBenchmarkRunRequest(BaseModel):
    force: bool = Field(False, description="Force re-running the benchmark and stream live progress/raw logs")
    recompute_baselines: bool = Field(False, description="Also recompute permanent baseline cache (Random, LC, Entropy, Coreset)")
    rounds: int = Field(5, ge=1, le=20)
    budget_per_round: int = Field(20, ge=1, le=200)
    seeds: List[int] = Field(default_factory=lambda: [1, 10, 100, 1000, 10000])
    test_ratio: float = Field(0.3, gt=0.05, lt=0.9)
    split_seed: int = Field(1)


class ALBenchmarkRoundPoint(BaseModel):
    round: int
    cumulative_budget: int
    top1_acc_mean: float
    top1_acc_std: float
    top5_acc_mean: float
    top5_acc_std: float
    macro_f1_mean: float
    macro_f1_std: float
    class_coverage_mean: float
    selection_latency_ms: float
    eval_latency_ms: float


class ALBenchmarkResponse(BaseModel):
    status: str = Field(..., description="COMPLETED, RUNNING, or NOT_RUN")
    source: str = Field(..., description="cached or live")
    run_id: Optional[str] = None
    active_run_id: Optional[str] = None
    generated_at: Optional[str] = None
    stream_url: Optional[str] = None
    status_url: Optional[str] = None
    phases: List[RebuildPhaseItem] = Field(default_factory=list)
    baseline: Optional[Dict[str, Any]] = None
    config: Optional[Dict[str, Any]] = None
    strategies: Dict[str, List[ALBenchmarkRoundPoint]] = Field(default_factory=dict)


class ALBenchmarkRunStatusResponse(BaseModel):
    run_id: str
    status: str
    progress_pct: float = 0.0
    current_step: Optional[Dict[str, Any]] = None
    phases: List[RebuildPhaseItem] = Field(default_factory=list)
    raw_logs: List[str] = Field(default_factory=list)
    next_log_offset: int = 0
    results: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None