from client import ApiError, Client


def client(*answers, **more):
    asked, slept, left = [], [], list(answers)

    def transport(path, params):
        assert path == "/items"
        asked.append(dict(params))
        return left.pop(0)

    return Client(transport, sleep=slept.append, **more), asked, slept


def page(ids, *following):
    return 200, {}, {"items": [{"id": i} for i in ids], **({"next": following[0]} if following else {})}


def ids(one):
    return [item["id"] for item in one.items()]


def error(one, status, *seen):
    found = []
    try:
        for item in one.items():
            found.append(item["id"])
    except ApiError as caught:
        assert caught.status == status and found == list(seen), (caught.status, found)
    else:
        raise AssertionError


one, asked, slept = client(page([1, 2], "a"), page([], "b"), page([2, 3], "c"), page([4], None))
assert ids(one) == [1, 2, 3, 4] and slept == []
assert "cursor" not in asked[0] and [a.get("cursor") for a in asked] == [None, "a", "b", "c"]
assert all(1 <= a["limit"] <= 100 for a in asked)
one, asked, _ = client(page([1]), limit=500)
assert ids(one) == [1] and asked[0]["limit"] == 100
one, asked, _ = client(page([1], "a"), page([2]))
walk = one.items()
assert next(walk)["id"] == 1 and len(asked) == 1
bad, busy = (503, {}, {}), (429, {"retry-after": "7"}, {})
one, asked, slept = client(bad, bad, bad, page([1], "a"), bad, page([2]))
assert ids(one) == [1, 2] and slept == [1, 2, 4, 1], slept
one, asked, slept = client(bad, bad, bad, bad)
error(one, 503)
assert slept == [1, 2, 4] and len(asked) == 4, slept
one, _, slept = client(busy, (429, {}, {}), bad, busy, bad, page([5]))
assert ids(one) == [5] and slept == [7, 1, 1, 7, 2], slept
one, asked, slept = client(*[bad, busy] * 3, (500, {}, {}))
error(one, 500)
one, asked, slept = client(page([1], "a"), *[busy] * 10)
error(one, 429, 1)
assert len(asked) == 11
one, *_ = client(*[busy] * 9, page([1], "a"), *[busy] * 9, page([2]))
assert ids(one) == [1, 2]
one, asked, slept = client((404, {}, {}))
error(one, 404)
assert slept == []
one, asked, _ = client(page([1], "a"), page([2], "a"))
error(one, 200, 1, 2)
one, _, _ = client(page([1], "a"), page([2]))
assert ids(one) == [1, 2]
