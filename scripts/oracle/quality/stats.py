"""The rule of the comparison: when a server is worse than another beyond noise."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from math import comb

SIGNIFICANCE = 0.05
MARGIN = 0.10
DRAWS = 10_000
SEED = 20261224

Key = tuple[str, str, int]
"""An item, a mode and a seed."""


@dataclass(frozen=True)
class Comparison:
    pairs: int
    ours: float
    theirs: float
    only_ours: int
    only_theirs: int
    p_worse: float
    lower: float
    """One-sided 95 % lower limit of ours minus theirs."""

    @property
    def verdict(self) -> str:
        if self.p_worse < SIGNIFICANCE:
            return "worse"
        return "equal within noise" if self.lower > -MARGIN else "not shown"


def compare(ours: dict[Key, bool], theirs: dict[Key, bool]) -> Comparison:
    """Compares two servers on the same items, modes and seeds."""
    if ours.keys() != theirs.keys() or not ours:
        raise ValueError("the two servers were not asked the same")
    only_ours = sum(ours[key] and not theirs[key] for key in ours)
    only_theirs = sum(theirs[key] and not ours[key] for key in ours)
    return Comparison(
        pairs=len(ours),
        ours=sum(ours.values()) / len(ours),
        theirs=sum(theirs.values()) / len(theirs),
        only_ours=only_ours,
        only_theirs=only_theirs,
        p_worse=sign_test(only_theirs, only_ours),
        lower=lower_limit(ours, theirs),
    )


def sign_test(against: int, for_us: int) -> float:
    """Chance of at least ``against`` heads in as many fair throws as there are uneven pairs."""
    throws = against + for_us
    return sum(comb(throws, heads) for heads in range(against, throws + 1)) / 2**throws


def lower_limit(ours: dict[Key, bool], theirs: dict[Key, bool]) -> float:
    """5th percentile of the mean difference over draws of the items, which are what varies most."""
    differences = defaultdict(list)
    for key in sorted(ours):
        differences[key[0]].append(ours[key] - theirs[key])
    groups = list(differences.values())
    draw = random.Random(SEED)
    means = []
    for _ in range(DRAWS):
        drawn = draw.choices(groups, k=len(groups))
        means.append(sum(map(sum, drawn)) / sum(map(len, drawn)))
    means.sort()
    return means[int(DRAWS * SIGNIFICANCE)]


def halves(passed: dict[Key, bool]) -> tuple[dict[Key, bool], dict[Key, bool]]:
    """One server's lower and upper seeds, as if they were two servers asked the same."""
    seeds = sorted({seed for _, _, seed in passed})
    half = len(seeds) // 2
    place = {seed: index % half for index, seed in enumerate(seeds[: 2 * half])}
    low, high = {}, {}
    for (item, mode, seed), ok in passed.items():
        if seed in place:
            side = low if seed in seeds[:half] else high
            side[item, mode, place[seed]] = ok
    return low, high
