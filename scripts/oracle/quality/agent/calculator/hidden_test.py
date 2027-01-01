import pathlib
import re

from calc import CalcError, evaluate

for path in pathlib.Path("calc").glob("*.py"):
    assert not re.search(r"\b(eval|exec|ast)\b", path.read_text()), path
good = {
    "1 + 2 * 3 - 4": 3, "2^3^2": 512, "-2^2": -4, "2^-1": 0.5, "--3": 3, "+3": 3, "2*-3": -6, "2^-2^2": 0.0625,
    ".5 + 2e3": 2000.5, "2.5E-1": 0.25, " 7 % 4 * 2 ": 6, "-7 % 4": 1, "8/4/2": 1, "(1+2)*3": 9, "-(2)^2": -4,
    "min(4)": 4, "max(1,2,abs(-9))": 9, "sqrt(16)^2": 16, "x*y_2": None, "2-3-4": -5, "- 2 * 3": -6, "10%4%3": 2,
}
for text, value in good.items():
    if value is not None:
        found = evaluate(text)
        assert abs(found - value) < 1e-12, (text, found)
assert evaluate("x * min(x, y)", {"x": 3, "y": 2}) == 6
bad = {
    "": 0, "1 +": 3, "1 + (2": 6, "1 2": 2, "2 $ 3": 2, "(1))": 3, "1 + * 2": 4, "3 / (1 - 1)": 2, "3 % 0": 2,
    "1 + foo": 4, "foo(1)": 0, "1+sqrt(1, 2)": 2, "min()": None, "sqrt(0-1)": 0, "2 + sqrt(-4)": 4, "abs(1": 5,
    "max(1,)": 6, "()": 1, "  #": 2, "sqrt": None, "1 , 2": 2,
}
for text, position in bad.items():
    try:
        found = evaluate(text)
    except CalcError as error:
        assert position is None or error.position == position, (text, error.position, position)
    else:
        raise AssertionError((text, found))
