import heapq


def _by_room(bookings):
    rooms = {}
    for index, (room, start, end) in enumerate(bookings):
        rooms.setdefault(room, []).append((start, end, index))
    return rooms


def clashes(bookings):
    found = []
    for mine in _by_room(bookings).values():
        running = []
        for start, end, index in sorted(mine):
            while running and running[0][0] <= start:
                heapq.heappop(running)
            found.extend((min(index, other), max(index, other)) for _, other in running)
            heapq.heappush(running, (end, index))
    return sorted(found)


def busiest(bookings):
    result = []
    for room, mine in _by_room(bookings).items():
        events = sorted([(start, 1) for start, _, _ in mine] + [(end, -1) for _, end, _ in mine])
        count, best, at = 0, 0, None
        for time, change in events:
            count += change
            if count > best:
                best, at = count, time
        result.append((room, best, at))
    return result


def free_slots(bookings, room, start, end, length):
    gaps, time = [], start
    for begin, finish in sorted((b[1], b[2]) for b in bookings if b[0] == room):
        if begin >= end:
            break
        if begin > time and begin - time >= length:
            gaps.append((time, begin))
        time = max(time, finish)
    if end > time and end - time >= length:
        gaps.append((time, end))
    return gaps
