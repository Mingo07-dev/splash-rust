import re

from .errors import CalcError

TOKEN = re.compile(r"\s*(?:(\d+(?:\.\d+)?)|([a-z]+)|([-+*/^(),]))")


def tokens(text):
    """(kind, value, position) of every token, then an "end"."""
    found, position = [], 0
    while position < len(text):
        match = TOKEN.match(text, position)
        if not match:
            raise CalcError("unexpected character", position)
        kind = ("number", "name", "sign")[match.lastindex - 1]
        found.append((kind, match.group(match.lastindex), position))
        position = match.end()
    return [*found, ("end", "", len(text))]
