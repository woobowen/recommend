"""Synthetic tie/duplicate/collision/off-catalog coverage for the frozen metric stack."""
from collections import Counter
import hashlib
from pathlib import Path
from random import Random

from lc_rec.beauty_llama_ed import independent_metrics as observed
from lc_rec.shuffle_v2.independent_beauty_review import ITEM_CUTOFFS, METRICS, row_metrics


def main():
    print('Independent metric adapter SHA-256',
          hashlib.sha256(Path(observed.__file__).read_bytes()).hexdigest())
    official = observed.load_source(observed.OFFICIAL, observed.OFFICIAL_SHA,
                                    'author_cce').compute_cce_metrics
    frozen = observed.load_source(observed.FROZEN_EVALUATOR, observed.FROZEN_EVALUATOR_SHA, 'frozen')
    generator = Random(5003)
    maximum = 0.
    for _ in range(1000):
        catalog = Counter({f'sid{i}': generator.randrange(1, 5) for i in range(21)})
        candidates = [f'sid{generator.randrange(28)}' for _ in range(20)]
        target = f'sid{generator.randrange(21)}'
        values, rank = row_metrics(candidates, target, catalog)
        baseline, first = frozen.ranking(candidates, target)
        baseline.update(frozen.cce(candidates, target, catalog))
        assert type(first) is int and first == rank
        cce = official(candidates, target, catalog, ITEM_CUTOFFS)
        maximum = max(maximum, *[abs(baseline[k] - v) for k, v in zip(METRICS, values, strict=True)],
                      *[abs(baseline[k] - v) for k, v in cce.items()])
    assert maximum <= 1e-13, maximum
    print(f'1000 synthetic cases of 20 ranked candidates, 16 metrics, maximum absolute difference {maximum:.17g}')


if __name__ == '__main__':
    main()
