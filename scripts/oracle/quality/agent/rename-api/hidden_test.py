import inspect
import pathlib
import warnings

warnings.simplefilter("error")
import audit
import store
import web
from jobs import export, mail

assert mail.greeting(1) == "Dear Ada,"
assert export.export("user", [1, 2]) == [{"name": "Ada", "orders": [3, 5]}, {"name": "Bo", "orders": []}]
assert web.ROUTES["/fetch_user"]({"id": "1"}) == {"name": "Ada"}
assert web.ROUTES["/fetch_user"]({"id": "1", "full": "1"}) == {"name": "Ada", "orders": [3, 5]}
assert web.ROUTES["/orders"]({"id": "1"}) == [3, 5]
assert audit.EVENTS and {name for name, _ in audit.EVENTS} == {"fetch_user"}
assert store.get_user(user_id=2) == {"name": "Bo"}
full = inspect.signature(store.get_user).parameters["full"]
assert full.kind is full.KEYWORD_ONLY and full.default is False
count = len(audit.EVENTS)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    assert store.fetch_user(1, True) == {"name": "Ada", "orders": [3, 5]}
    assert store.fetch_user(id=1) == {"name": "Ada"}
assert [one.category for one in caught] == [DeprecationWarning] * 2
assert all(pathlib.Path(one.filename).name == "hidden_test.py" for one in caught), caught[0].filename
assert len(audit.EVENTS) == count + 2
readme = pathlib.Path("README.md").read_text()
assert "get_user" in readme and "/fetch_user" in readme
