import store

ROUTES = {}


def route(path):
    def keep(handler):
        ROUTES[path] = handler
        return handler

    return keep


@route("/fetch_user")
def user_page(query):
    return store.get_user(int(query["id"]), full=query.get("full") == "1")


@route("/orders")
def orders_page(query):
    return store.get_user(int(query["id"]), full=True)["orders"]
