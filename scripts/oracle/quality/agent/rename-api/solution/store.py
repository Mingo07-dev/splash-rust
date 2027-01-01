import warnings

from audit import record

USERS = {1: {"name": "Ada", "orders": [3, 5]}, 2: {"name": "Bo", "orders": []}}


def get_user(user_id, *, full=False):
    record("fetch_user", user_id)
    user = USERS[user_id]
    return dict(user) if full else {"name": user["name"]}


def fetch_user(id, full=False):
    warnings.warn("fetch_user is now get_user", DeprecationWarning, stacklevel=2)
    return get_user(id, full=full)
