from store import get_user


def greeting(id):
    return f"Dear {get_user(id)['name']},"
