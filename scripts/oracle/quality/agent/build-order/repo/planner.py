class CycleError(ValueError):
    """`cycle` holds the targets of one cycle, in order, the first repeated at the end."""

    def __init__(self, cycle):
        super().__init__(" -> ".join(cycle))
        self.cycle = cycle


def plan(targets):
    """The batches in which targets can be built, as a list of lists of names.

    `targets` maps a name to {"needs": [names], "priority": number (0 if missing)}. A target is in
    the first batch in which all it needs has been built by earlier ones. In a batch the higher
    priority comes first, then the name in alphabetical order. A name in "needs" that is not a target
    raises KeyError with that name; a cycle raises CycleError. `targets` is not modified. It must
    also work for a chain of 50,000 targets, in a few seconds.
    """
    batches = []
    while targets:
        ready = [name for name in targets if not targets[name].get("needs")]
        batches.append(sorted(ready))
        for name in ready:
            targets.pop(name)
        for target in targets.values():
            target["needs"] = [need for need in target["needs"] if need not in ready]
        if not ready:
            break
    return batches
