from typing import List
import numpy as np


class RandomSamplingSelector:
    def select_query_batch(
        self,
        pool_size: int,
        query_budget: int,
        seed: int,
    ) -> List[int]:
        chosen_k = min(int(query_budget), int(pool_size))
        if chosen_k <= 0:
            return []
        rng = np.random.RandomState(int(seed))
        return rng.choice(int(pool_size), size=chosen_k, replace=False).tolist()
