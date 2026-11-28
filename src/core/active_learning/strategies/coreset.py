from typing import List
import torch


class CoresetSelector:
    def select_query_batch(
        self,
        unlabeled_features: torch.Tensor,
        labeled_features: torch.Tensor,
        query_budget: int,
    ) -> List[int]:
        chosen_k = min(int(query_budget), int(unlabeled_features.shape[0]))
        if chosen_k <= 0:
            return []
        with torch.inference_mode():
            min_dists = torch.cdist(unlabeled_features, labeled_features, p=2).min(dim=1).values
            selected: List[int] = []
            for _ in range(chosen_k):
                idx = int(torch.argmax(min_dists).item())
                selected.append(idx)
                dists_to_new = torch.norm(unlabeled_features - unlabeled_features[idx], p=2, dim=1)
                min_dists = torch.minimum(min_dists, dists_to_new)
                min_dists[idx] = -1.0
        return selected
