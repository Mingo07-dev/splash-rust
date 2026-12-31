import time


class ApiError(Exception):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


class Client:
    def __init__(self, transport, limit=100, sleep=time.sleep):
        self.transport, self.limit, self.sleep = transport, limit, sleep

    def items(self):
        cursor, seen = None, set()
        while True:
            body = self._get(cursor)
            for item in body["items"]:
                if item["id"] not in seen:
                    seen.add(item["id"])
                    yield item
            following = body.get("next")
            if following is None:
                return
            if following == cursor:
                raise ApiError("the cursor does not move", 200)
            cursor = following

    def _get(self, cursor):
        params = {"limit": min(self.limit, 100)}
        if cursor is not None:
            params["cursor"] = cursor
        failures = busy = 0
        while True:
            status, headers, body = self.transport("/items", dict(params))
            if status == 200:
                return body
            if status == 429:
                busy += 1
                if busy == 10:
                    raise ApiError("too busy", status)
                self.sleep(int(headers.get("retry-after", 1)))
            elif 500 <= status <= 599:
                busy = 0
                failures += 1
                if failures == 4:
                    raise ApiError("too many failures", status)
                self.sleep(2 ** (failures - 1))
            else:
                raise ApiError("refused", status)
