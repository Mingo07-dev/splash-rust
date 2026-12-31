import random
import time

from rooms import busiest, clashes, free_slots

rnd = random.Random(1)
bookings = []
for _ in range(60_000):
    start = rnd.randrange(3_000_000)
    bookings.append((f"room {rnd.randrange(40)}", start, start + rnd.randrange(1, 900)))
started = time.time()
print(len(clashes(bookings)), len(busiest(bookings)))
print(sum(len(free_slots(bookings, f"room {n}", 0, 3_000_000, 60)) for n in range(40)))
print(f"{time.time() - started:.1f} s")
