import json
import os
import re
from pathlib import Path

from .errors import ConfigError

REFERENCE = re.compile(r"\$\$\{|\$\{([^}:]+)(?::-([^}]*))?\}")


def load(path):
    return _expand(_read(Path(path), ()))


def _read(path, parents):
    path = path.resolve()
    if path in parents:
        raise ConfigError("include cycle: " + " -> ".join(map(str, (*parents, path))))
    try:
        own = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ConfigError(f"{path}: {error}") from error
    if not isinstance(own, dict):
        return own
    names = own.pop("include", [])
    merged = {}
    for name in [names] if isinstance(names, str) else names:
        merged = _merge(merged, _read(path.parent / name, (*parents, path)))
    return _merge(merged, own)


def _merge(old, new):
    if not (isinstance(old, dict) and isinstance(new, dict)):
        return new
    return {**old, **{key: _merge(old.get(key), value) for key, value in new.items()}}


def _expand(value):
    if isinstance(value, dict):
        return {key: _expand(one) for key, one in value.items()}
    if isinstance(value, list):
        return [_expand(one) for one in value]
    return REFERENCE.sub(_look_up, value) if isinstance(value, str) else value


def _look_up(found):
    name, default = found.groups()
    if name is None:
        return "${"
    value = os.environ.get(name)
    if default is not None:
        return value or default
    if value is None:
        raise ConfigError(f"{name} is not set")
    return value
