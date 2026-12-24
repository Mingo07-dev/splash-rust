"""The answers of ``items_maths.HARDER`` found another way, in their order, for the tests."""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import factorial, isqrt


def digit_sums() -> int:
    return sum(sum(map(int, str(n))) == 13 for n in range(1, 10001))


def tilings(rows: int = 4, columns: int = 7) -> int:
    @lru_cache(None)
    def fill(taken: int) -> int:
        free = next((cell for cell in range(rows * columns) if not taken >> cell & 1), None)
        if free is None:
            return 1
        ways = 0
        if (free + 1) % rows and not taken >> (free + 1) & 1:
            ways += fill(taken | 1 << free | 1 << (free + 1))
        if free + rows < rows * columns:
            ways += fill(taken | 1 << free | 1 << (free + rows))
        return ways

    return fill(0)


def flips(wanted: str = "HTHH") -> int:
    """Expected flips from the chance that the sequence has not appeared yet, flip by flip."""
    chance = {"": 1.0}
    expected = 0.0
    while sum(chance.values()) > 1e-15:
        expected += sum(chance.values())
        following: dict[str, float] = {}
        for seen, weight in chance.items():
            for side in "HT":
                now = (seen + side)[-len(wanted) :]
                if now != wanted:
                    now = now[-len(wanted) + 1 :]
                    following[now] = following.get(now, 0) + weight / 2
        chance = following
    return round(expected)


def hands() -> int:
    """Hands by the count of cards of each suit."""
    ways = [1, 13, 78, 286, 715, 1287]
    total = 0
    for counts in product(range(1, 6), repeat=4):
        if sum(counts) == 5:
            hand = 1
            for count in counts:
                hand *= ways[count]
            total += hand
    return total


def last_digits() -> str:
    value = 1
    for _ in range(2026):
        value = value * 7 % 1000
    return f"{value:03}"


def paths(size: int = 8) -> int:
    @lru_cache(None)
    def ways(x: int, y: int) -> int:
        if x > size or y > size or y > x + 2:
            return 0
        return 1 if x == y == size else ways(x + 1, y) + ways(x, y + 1)

    return ways(0, 0)


def divisors() -> int:
    number = factorial(10)
    small = [one for one in range(1, isqrt(number) + 1) if number % one == 0]
    return sum(set(small) | {number // one for one in small})


def triangles() -> int:
    return sum(a + b > 60 - a - b >= b for a in range(1, 60) for b in range(a, 60))


def payment() -> float:
    """The payment that leaves nothing owed, by halving."""
    low, high = 0.0, 12000.0
    for _ in range(100):
        middle = (low + high) / 2
        owed = 12000.0
        for _ in range(36):
            owed = owed * 1.005 - middle
        low, high = (middle, high) if owed > 0 else (low, middle)
    return round(low, 2)


def two_colours() -> Fraction:
    drawn = [len(set(balls)) for balls in combinations("RRRRRBBBBGGG", 3)]
    return Fraction(drawn.count(2), len(drawn))


def books() -> int:
    return sum(len(set(given)) == 4 for given in product(range(4), repeat=7))


def remainders() -> int:
    return next(n for n in range(1, 1002) if (n % 7, n % 11, n % 13) == (3, 5, 7))


def quadruples() -> int:
    return sum(sum(four) == 20 for four in product(range(9), repeat=4))


def anagrams() -> int:
    @lru_cache(None)
    def ways(left: tuple[int, ...], after_a: bool) -> int:
        if not any(left):
            return 1
        total = 0
        for letter, count in enumerate(left):
            if count and not (letter == 0 and after_a):
                rest = left[:letter] + (count - 1,) + left[letter + 1 :]
                total += ways(rest, letter == 0)
        return total

    return ways((3, 2, 2, 1, 1, 1), False)


ANSWERS = [
    digit_sums,
    tilings,
    flips,
    hands,
    last_digits,
    paths,
    divisors,
    triangles,
    payment,
    two_colours,
    books,
    remainders,
    quadruples,
    anagrams,
]
