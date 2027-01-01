import re

from .errors import CalcError

TOKEN = re.compile(r"((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)|([A-Za-z_]\w*)|([-+*/%^(),])")


def tokens(text):
    found, position = [], 0
    while position < len(text):
        if text[position].isspace():
            position += 1
            continue
        match = TOKEN.match(text, position)
        if not match:
            raise CalcError("unexpected character", position)
        kind = ("number", "name", "sign")[match.lastindex - 1]
        found.append((kind, match.group(), position))
        position = match.end()
    return [*found, ("end", "", len(text))]
