from typing import Any, Dict, List
import torch
from src.core.active_learning.base import BaseActiveLearningScorer


class LeastConfidenceScorer(BaseActiveLearningScorer):
    name: str = "least_confidence"

    def compute_box_score(self, detection: Dict[str, Any]) -> float:
        conf = float(detection.get("confidence", 0.0))
        return max(0.0, min(1.0, 1.0 - conf))


class LeastConfidenceSelector:
    def select_query_batch(
        self,
        probabilities: torch.Tensor,
        query_budget: int,
    ) -> List[int]:
        chosen_k = min(int(query_budget), int(probabilities.shape[0]))
        if chosen_k <= 0:
            return []
        with torch.inference_mode():
            scores = 1.0 - probabilities.max(dim=-1).values
            return torch.topk(scores, k=chosen_k).indices.cpu().tolist()
