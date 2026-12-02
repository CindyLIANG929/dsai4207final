"""Small statistics helpers, kept explicit rather than imported from scipy.

Everything here answers one question: given that the same pairs were asked under
every condition, is a difference bigger than the noise? Proportions on 100 items
carry +-10 point intervals, so a bare percentage next to another percentage is not
evidence. Three pieces are enough:

    wilson        interval on a single proportion (better than normal at the edges)
    mcnemar_exact exact two sided test on the discordant pairs
    bootstrap     interval on a paired difference, resampling pairs not conditions
"""

from __future__ import annotations

import math
import random
from collections import Counter


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for k successes out of n, without the normal approximation's
    habit of producing bounds outside [0, 1] on small samples."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(only_new: int, only_base: int) -> float:
    """Two sided exact p for b/c discordant counts.

    The normal approximation is what most people reach for, but the discordant
    counts here are often below 25, where it is anti-conservative -- it would call
    a 7 vs 1 split significant when the exact test will not.
    """
    n = only_new + only_base
    if n == 0:
        return 1.0
    k = min(only_new, only_base)
    # two sided: probability of a split at least this lopsided under p = 0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjustment. Comparing eleven conditions against one
    baseline is eleven chances to find a five percent coincidence."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for rank, (name, p) in enumerate(items):
        adjusted = min(1.0, (m - rank) * p)
        running = max(running, adjusted)
        out[name] = running
    return out


def bootstrap_delta(pairs: list[tuple[str, bool, bool]], reps: int = 4000,
                    seed: int = 4207) -> tuple[float, float, float]:
    """Paired bootstrap of (new accuracy - baseline accuracy).

    Resampling items (not conditions) keeps the pairing: a pair that is hard for
    both conditions stays hard in every replicate, which is exactly the structure
    the McNemar test is exploiting.
    """
    if not pairs:
        return 0.0, 0.0, 1.0
    rng = random.Random(seed)
    n = len(pairs)
    deltas = []
    for _ in range(reps):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        new = sum(1 for _, a, _ in sample if a) / n
        base = sum(1 for _, _, b in sample if b) / n
        deltas.append(new - base)
    deltas.sort()
    lo = deltas[int(0.025 * reps)]
    hi = deltas[int(0.975 * reps) - 1]
    point = sum(1 for _, a, _ in pairs if a) / n - sum(1 for _, _, b in pairs if b) / n
    return point, lo, hi


def summarise_counts(counter: Counter) -> dict:
    return dict(sorted(counter.items(), key=lambda kv: -kv[1]))
