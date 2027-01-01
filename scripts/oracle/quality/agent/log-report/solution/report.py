import json
import re
import statistics
import sys

LINE = re.compile(r"(\S+) REQ \S+ (\S+) status=(\d+)(?: time=([\d.]+)(ms|s))?")
count = errors = 0
routes, times = {}, []
for line in open(sys.argv[1], encoding="utf-8"):
    found = LINE.match(line)
    if not found:
        continue
    at, path, status, time, unit = found.groups()
    route = re.sub(r"(?<=/)\d+(?=/|$)", ":id", path.split("?")[0])
    count += 1
    errors += int(status) >= 500
    routes[route] = routes.get(route, 0) + 1
    if time:
        times.append({"route": route, "ms": round(float(time) * (1000 if unit == "s" else 1), 3), "at": at})
times.sort(key=lambda one: (-one["ms"], one["at"]))
median = statistics.median(one["ms"] for one in times) if times else None
print(json.dumps({"requests": count, "errors": errors, "by_route": routes, "median_ms": median, "slowest": times[:3]}))
