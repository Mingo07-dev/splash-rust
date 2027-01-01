import time


class Cache:
    def __init__(self, size, ttl, clock=time.monotonic):
        self.size, self.ttl, self.clock = size, ttl, clock
        self._data = {}
        self._hits = self._misses = self._evictions = 0

    def _drop_expired(self):
        now = self.clock()
        self._data = {key: entry for key, entry in self._data.items() if entry[1] > now}

    def get(self, key, default=None):
        self._drop_expired()
        if key not in self._data:
            self._misses += 1
            return default
        self._hits += 1
        entry = self._data.pop(key)
        self._data[key] = entry
        return entry[0]

    def set(self, key, value):
        self._drop_expired()
        self._data.pop(key, None)
        if len(self._data) >= self.size:
            self._data.pop(next(iter(self._data)))
            self._evictions += 1
        self._data[key] = (value, self.clock() + self.ttl)

    def __len__(self):
        self._drop_expired()
        return len(self._data)

    def stats(self):
        return {"hits": self._hits, "misses": self._misses, "evictions": self._evictions}
