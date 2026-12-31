from cache import Cache

now = [0]
c = Cache(2, 10, lambda: now[0])
c.set("a", None)
assert c.get("a", "x") is None and c.stats() == {"hits": 1, "misses": 0, "evictions": 0}
c.set("b", 0)
assert c.get("b", 5) == 0
c.set("a", 1)
assert len(c) == 2 and c.stats()["evictions"] == 0
c.set("c", 3)
assert c.get("b", "gone") == "gone" and c.get("a") == 1 and c.stats()["evictions"] == 1
now[0] = 9
assert c.get("a") == 1
now[0] = 10
assert c.get("a", "old") == "old" and len(c) == 0
c.set("d", 4)
assert c.stats()["evictions"] == 1 and len(c) == 1 and c.get("c", "no") == "no"
e = Cache(3, 10, lambda: now[0])
now[0] = 100
e.set("a", 1)
now[0] = 105
e.set("b", 2)
e.set("c", 3)
e.get("a")
now[0] = 110
e.set("d", 4)
assert e.stats()["evictions"] == 0 and [e.get(k) for k in "abcd"] == [None, 2, 3, 4]
e.set("f", 6)
assert e.get("b") is None and e.get("c") == 3 and e.stats()["evictions"] == 1
f = Cache(2, 10, lambda: now[0])
f.set("x", 1)
f.set("y", 2)
f.set("x", 3)
f.set("z", 4)
assert f.get("x") == 3 and f.get("y") is None
