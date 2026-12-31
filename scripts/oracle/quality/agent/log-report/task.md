Write `report.py`. `python3 report.py access.log` must read the log (look at its lines first, they are
not all alike) and print one JSON object:

- `requests`: how many requests there are (lines with `REQ`);
- `errors`: how many of them have a status of 500 or more;
- `by_route`: for each route, the number of requests. A route is the path without its query string and
  with every segment that is a whole number replaced by `:id` (`/api/items/42?q=1` is `/api/items/:id`);
- `median_ms`: the median time of the requests that state one, in milliseconds, as a number;
- `slowest`: the three slowest requests as `{"route": ..., "ms": ..., "at": <timestamp of the line>}`,
  the slowest first; if two took the same time, the earlier timestamp first.

It must work on other logs of the same kind too, also on one without any request (`median_ms` is then
null and `slowest` empty).
