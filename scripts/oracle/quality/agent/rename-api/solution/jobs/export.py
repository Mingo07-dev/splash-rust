import store

READERS = {"user": "get_user"}


def export(kind, ids):
    read = getattr(store, READERS[kind])
    return [read(id, full=True) for id in ids]
