import json
import os
import pathlib
import tempfile

from settings import ConfigError, load

root = pathlib.Path(tempfile.mkdtemp(dir="."))
(root / "sub").mkdir()


def put(name, value):
    (root / name).write_text(value if isinstance(value, str) else json.dumps(value))
    return str(root / name)


def fails(path, *words):
    try:
        load(path)
    except ConfigError as error:
        assert all(word in str(error) for word in words), (path, str(error))
    else:
        raise AssertionError(path)


for name in ("NOPE", "DB_HOST"):
    os.environ.pop(name, None)
os.environ.update(EMPTY="", NAME="n1")
assert load("examples/app.json") == {"db": {"host": "localhost", "port": 5432}, "debug": False}
put("sub/deep.json", {"a": {"x": 1, "y": {"p": 1}}, "l": [1, 2], "only": True, "bad": "${NOPE}"})
put("sub/mid.json", {"include": "deep.json", "a": {"y": {"q": 2}}})
put("other.json", {"a": {"x": 5}, "l": [3], "bad": "fine"})
main = put("main.json", {"include": ["sub/mid.json", "other.json", "sub/deep.json", "other.json"], "a": {"z": "${NAME}-${EMPTY:-e}"}})
assert load(main) == {"a": {"x": 5, "y": {"p": 1, "q": 2}, "z": "n1-e"}, "l": [3], "only": True, "bad": "fine"}
found = load(put("s.json", {"v": ["$${NAME}", {"k": "a${NAME}b${NAME}"}, "$5", 3, None]}))
assert found == {"v": ["${NAME}", {"k": "an1bn1"}, "$5", 3, None]}, found
assert load(put("e.json", {"v": "[${EMPTY}]", "w": "${NOPE:-}"})) == {"v": "[]", "w": ""}
os.environ["TRICK"] = "${NOPE}"
assert load(put("t.json", {"v": "${TRICK}"})) == {"v": "${NOPE}"}
fails(put("u.json", {"v": ["${NOPE}"]}), "NOPE")
put("c1.json", {"include": "c2.json"})
put("c2.json", {"include": ["c1.json"]})
fails(str(root / "c1.json"), "c1.json", "c2.json")
fails(put("self.json", {"include": "./self.json"}), "self.json")
fails(put("m.json", {"include": "missing.json"}), "missing.json")
fails(put("broken.json", "{"), "broken.json")
fails(str(root / "nothing.json"), "nothing.json")
