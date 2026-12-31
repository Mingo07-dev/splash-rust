from store import fetch_user as load


def greeting(id):
    return f"Dear {load(id, False)['name']},"
