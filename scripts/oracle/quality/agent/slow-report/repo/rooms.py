def clashes(bookings):
    """Pairs (i, j), i < j, of the bookings of the same room whose times overlap, in ascending order.

    A booking is (room, start, end) with start < end; one that starts when another ends does not overlap.
    """
    found = []
    for i in range(len(bookings)):
        for j in range(i + 1, len(bookings)):
            a, b = bookings[i], bookings[j]
            if a[0] == b[0] and a[1] < b[2] and b[1] < a[2]:
                found.append((i, j))
    return found


def busiest(bookings):
    """For each room, in order of first appearance: (room, most bookings at once, first time it happens)."""
    result = []
    for room in [b[0] for b in bookings]:
        if room in [r[0] for r in result]:
            continue
        best = (0, None)
        for time in sorted(b[1] for b in bookings if b[0] == room):
            count = len([b for b in bookings if b[0] == room and b[1] <= time < b[2]])
            if count > best[0]:
                best = (count, time)
        result.append((room, best[0], best[1]))
    return result


def free_slots(bookings, room, start, end, length):
    """The gaps of at least `length` in which `room` is free between `start` and `end`, as (from, to)."""
    gaps, time = [], start
    while time < end:
        taken = [b for b in bookings if b[0] == room and b[1] <= time < b[2]]
        if taken:
            time = min(b[2] for b in taken)
            continue
        following = [b[1] for b in bookings if b[0] == room and b[1] > time]
        until = min([*following, end])
        if until - time >= length:
            gaps.append((time, until))
        time = until
    return gaps
