import random
import time

from rooms import busiest, clashes, free_slots


def slow_clashes(b):
    n = range(len(b))
    return [(i, j) for i in n for j in n if i < j and b[i][0] == b[j][0] and b[i][1] < b[j][2] and b[j][1] < b[i][2]]


def slow_busiest(b):
    out = []
    for room in dict.fromkeys(x[0] for x in b):
        best = (0, None)
        for t in sorted(x[1] for x in b if x[0] == room):
            count = sum(x[0] == room and x[1] <= t < x[2] for x in b)
            if count > best[0]:
                best = (count, t)
        out.append((room, *best))
    return out


def slow_free(b, room, start, end, length):
    gaps, t = [], start
    while t < end:
        taken = [x for x in b if x[0] == room and x[1] <= t < x[2]]
        if taken:
            t = min(x[2] for x in taken)
            continue
        until = min([*(x[1] for x in b if x[0] == room and x[1] > t), end])
        if until - t >= length:
            gaps.append((t, until))
        t = until
    return gaps


rnd = random.Random(5)
for case in range(400):
    span = rnd.choice([12, 60, 400])
    b = []
    for _ in range(rnd.randrange(0, 25)):
        s = rnd.randrange(span)
        b.append((rnd.choice("xyz"), s, s + rnd.randrange(1, 15)))
    before = list(b)
    assert clashes(b) == slow_clashes(b), b
    assert busiest(b) == slow_busiest(b), b
    lo = rnd.randrange(-5, span)
    args = (rnd.choice("xyzw"), lo, lo + rnd.randrange(0, span + 9), rnd.randrange(1, 6))
    assert free_slots(b, *args) == slow_free(b, *args), (b, args)
    assert b == before
b = []
for _ in range(60_000):
    s = rnd.randrange(3_000_000)
    b.append((f"r{rnd.randrange(40)}", s, s + rnd.randrange(1, 900)))
started = time.time()
clashes(b), busiest(b), [free_slots(b, f"r{n}", 0, 3_000_000, 60) for n in range(40)]
assert time.time() - started < 8, time.time() - started
