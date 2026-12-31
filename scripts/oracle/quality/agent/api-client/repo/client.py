import time


class ApiError(Exception):
    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


class Client:
    def __init__(self, transport, limit=100, sleep=time.sleep):
        self.transport, self.limit, self.sleep = transport, limit, sleep

    def items(self):
        """Yields every item, page by page: a page is asked for only when it is needed."""
        cursor = None
        while True:
            body = self._get({"limit": self.limit, "cursor": cursor})
            if not body["items"]:
                return
            yield from body["items"]
            cursor = body["next"]

    def _get(self, params):
        for attempt in range(3):
            status, headers, body = self.transport("/items", params)
            if status == 200:
                return body
            self.sleep(attempt)
        raise ApiError("too many failures", status)
