class CycleError(ValueError):
    def __init__(self, cycle):
        super().__init__(" -> ".join(cycle))
        self.cycle = cycle


def plan(targets):
    left = {name: set(target.get("needs") or ()) for name, target in targets.items()}
    users = {name: [] for name in targets}
    for name, needs in left.items():
        for need in needs:
            users[need].append(name)
    batches, ready = [], [name for name, needs in left.items() if not needs]
    while ready:
        ready.sort(key=lambda name: (-targets[name].get("priority", 0), name))
        batches.append(ready)
        following = []
        for name in ready:
            left.pop(name)
            for user in users[name]:
                left[user].discard(name)
                if not left[user]:
                    following.append(user)
        ready = following
    if left:
        name, seen = next(iter(left)), {}
        while name not in seen:
            seen[name] = len(seen)
            name = next(iter(left[name]))
        raise CycleError([*list(seen)[seen[name] :], name])
    return batches
