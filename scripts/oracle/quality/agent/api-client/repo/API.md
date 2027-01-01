# The API, as seen by the client

`transport(path, params)` returns `(status, headers, body)`; `body` is a dict, header names are in lower
case. `GET /items` takes `limit` (at most 100, else status 400) and `cursor` (left out for the first page).

- 200: `{"items": [...], "next": "<cursor>"}`. The last page has no `next`, or a null one. A page may have
  no items and still have a `next`. An item seen on a page may come again on the next one: the client
  yields each `id` once.
- 429: wait `retry-after` seconds (header; a whole number as a string; 1 if missing), then ask again.
- 500 to 599: ask again after 1, 2, then 4 seconds. The fourth failure in a row raises `ApiError`.
- A 429 is no failure and does not end a row of failures, but after ten in a row for the same page the
  client raises `ApiError` too. A 200 starts all counts again.
- Any other status raises `ApiError` at once. `ApiError.status` is the last status seen.
- A `next` equal to the cursor just asked for is a server's bug: raise `ApiError` (status 200) after the
  items of that page.
