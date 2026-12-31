from audit import record

USERS = {1: {"name": "Ada", "orders": [3, 5]}, 2: {"name": "Bo", "orders": []}}


def fetch_user(id, full):
    record("fetch_user", id)
    user = USERS[id]
    return dict(user) if full else {"name": user["name"]}
