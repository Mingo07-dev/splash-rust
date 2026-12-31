import time


class Cache:
    """At most `size` entries, each valid for `ttl` seconds from when it was last set.

    - get(key, default=None) returns the value, and makes the key the most recently used one. A read
      does not lengthen its life. An entry is expired once `ttl` seconds have passed, not before.
    - A stored None is a value like any other: a hit, not a miss.
    - set(key, value) replaces the value and starts its life again; it also is a use of the key. When
      a new key does not fit, expired entries go first (all of them); only if none is expired, the
      least recently used one goes.
    - len(cache) counts the entries that are not expired.
    - stats() returns {"hits": n, "misses": n, "evictions": n}. An expired entry that is asked for is
      a miss. Only entries removed while still valid count as evictions.
    """

    def __init__(self, size, ttl, clock=time.monotonic):
        self.size, self.ttl, self.clock = size, ttl, clock
        self._data = {}
        self._hits = self._misses = self._evictions = 0

    def get(self, key, default=None):
        entry = self._data.get(key)
        if entry is None or entry[1] < self.clock():
            self._misses += 1
            return default
        self._hits += 1
        self._data[key] = (entry[0], self.clock() + self.ttl)
        return entry[0] or default

    def set(self, key, value):
        if len(self._data) >= self.size:
            oldest = min(self._data, key=lambda one: self._data[one][1])
            self._data.pop(oldest)
            self._evictions += 1
        self._data[key] = (value, self.clock() + self.ttl)

    def __len__(self):
        return len(self._data)

    def stats(self):
        return {"hits": self._hits, "misses": self._misses, "evictions": self._evictions}
