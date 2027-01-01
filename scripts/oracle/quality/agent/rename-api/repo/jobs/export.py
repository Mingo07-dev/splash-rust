import store

READERS = {"user": "fetch_user"}


def export(kind, ids):
    read = getattr(store, READERS[kind])
    return [read(id, True) for id in ids]
