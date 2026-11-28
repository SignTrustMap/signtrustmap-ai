from typing import List
import torch


class EntropySelector:
    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = float(eps)

    def select_query_batch(
        self,
        probabilities: torch.Tensor,
        query_budget: int,
    ) -> List[int]:
        chosen_k = min(int(query_budget), int(probabilities.shape[0]))
        if chosen_k <= 0:
            return []
        with torch.inference_mode():
            probs = torch.clamp(probabilities, min=self.eps)
            scores = -(probs * torch.log(probs)).sum(dim=-1)
            return torch.topk(scores, k=chosen_k).indices.cpu().tolist()
