import json
import re
import statistics
import subprocess
import sys


def run(name):
    out = subprocess.run([sys.executable, "report.py", name], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def expected(text):
    seen, routes, errors, times = 0, {}, 0, []
    for line in text.splitlines():
        found = re.match(r"(\S+) REQ \S+ (\S+) status=(\d+)(?: time=([\d.]+)(ms|s))?$", line)
        if not found:
            continue
        at, path, status, time, unit = found.groups()
        route = "/".join(":id" if part.isdigit() else part for part in path.split("?")[0].split("/"))
        seen += 1
        errors += int(status) >= 500
        routes[route] = routes.get(route, 0) + 1
        if time:
            times.append((round(float(time) * (1000 if unit == "s" else 1), 6), at, route))
    times.sort(key=lambda one: (-one[0], one[1]))
    return seen, errors, routes, statistics.median(t[0] for t in times) if times else None, times[:3]


extra = (
    "2026-01-01T00:00:02Z REQ GET /a/1/b/22?x=/9 status=500 time=1.5s\n"
    "2026-01-01T00:00:01Z REQ GET /a/v2 status=499 time=1500ms\n"
    "2026-01-01T00:00:03Z WARN slow REQUEST seen\n"
    "2026-01-01T00:00:04Z REQ DELETE /a/v2 status=503\n"
)
for name, text in (("access.log", None), ("extra.log", extra), ("none.log", "\n-- log rotated --\n")):
    if text is None:
        text = open(name).read()
    else:
        open(name, "w").write(text)
    seen, errors, routes, median, slowest = expected(text)
    got = run(name)
    assert (got["requests"], got["errors"], got["by_route"]) == (seen, errors, routes), (name, got)
    assert got["median_ms"] == median or abs(got["median_ms"] - median) < 1e-6, (name, got["median_ms"], median)
    assert len(got["slowest"]) == len(slowest), name
    for one, (ms, at, route) in zip(got["slowest"], slowest):
        assert one["route"] == route and one["at"] == at and abs(one["ms"] - ms) < 1e-6, (name, one)
