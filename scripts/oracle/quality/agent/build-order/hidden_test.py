import copy
import time

from planner import CycleError, plan

targets = {"app": {"needs": ["lib", "ui", "lib"], "priority": 1}, "ui": {"needs": ["lib"]}, "lib": {}, "docs": {"priority": 3}}
before = copy.deepcopy(targets)
assert plan(targets) == [["docs", "lib"], ["ui"], ["app"]] and targets == before
assert plan({}) == []
assert plan({"a": {"priority": 2}, "b": {"priority": 2}, "c": {"priority": 10}}) == [["c", "a", "b"]]
try:
    plan({"a": {"needs": ["b"]}, "b": {"needs": ["zzz"]}})
except KeyError as error:
    assert error.args[0] == "zzz"
else:
    raise AssertionError
for graph in (
    {"a": {"needs": ["b"]}, "b": {"needs": ["c"]}, "c": {"needs": ["b"]}, "d": {}, "e": {"needs": ["a"]}},
    {"x": {"needs": ["x"]}},
):
    try:
        plan(graph)
    except CycleError as error:
        cycle = error.cycle
        assert cycle[0] == cycle[-1] and len(cycle) == len(set(cycle)) + 1, cycle
        steps = list(zip(cycle, cycle[1:]))
        needs = all(b in graph[a].get("needs", []) for a, b in steps)
        needed = all(a in graph[b].get("needs", []) for a, b in steps)
        assert needs or needed, cycle
    else:
        raise AssertionError
size = 50_000
chain = {f"t{i}": {"needs": [f"t{i - 1}"] if i else []} for i in reversed(range(size))}
started = time.time()
assert plan(chain) == [[f"t{i}"] for i in range(size)]
chain["t0"]["needs"] = [f"t{size - 1}"]
try:
    plan(chain)
except CycleError as error:
    assert len(error.cycle) == size + 1
else:
    raise AssertionError
assert time.time() - started < 10
