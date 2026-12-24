"""A solution of each new coding item, in the order of ``items_code.HARDER``: the tests run them."""

EVALUATE = r'''
import re

def evaluate(text):
    tokens = re.findall(r"\s*(\d+\.?\d*|\.\d+|\*\*|[-+*/()]|\S)", text)
    place = 0

    def peek():
        return tokens[place] if place < len(tokens) else None

    def take():
        nonlocal place
        place += 1
        return tokens[place - 1]

    def total():
        value = product()
        while peek() in ("+", "-"):
            value = value + product() if take() == "+" else value - product()
        return value

    def product():
        value = signed()
        while peek() in ("*", "/"):
            value = value * signed() if take() == "*" else value / signed()
        return value

    def signed():
        if peek() in ("+", "-"):
            return signed() if take() == "+" else -signed()
        value = atom()
        if peek() == "**":
            take()
            return value ** signed()
        return value

    def atom():
        if peek() is None:
            raise ValueError("unexpected end")
        token = take()
        if token == "(":
            value = total()
            if peek() != ")":
                raise ValueError("missing )")
            take()
            return value
        if not re.fullmatch(r"\d+\.?\d*|\.\d+", token):
            raise ValueError(token)
        return float(token)

    value = total()
    if peek() is not None:
        raise ValueError(peek())
    return value
'''

CRON_NEXT = r'''
from datetime import timedelta

def cron_next(expression, after):
    def values(field, low, high):
        found = set()
        for part in field.split(","):
            span, _, step = part.partition("/")
            if span == "*":
                first, last = low, high
            elif "-" in span:
                first, last = map(int, span.split("-"))
            else:
                first = last = int(span)
            found.update(range(first, last + 1, int(step or 1)))
        return found

    fields = expression.split()
    minutes, hours = values(fields[0], 0, 59), values(fields[1], 0, 23)
    days, months = values(fields[2], 1, 31), values(fields[3], 1, 12)
    weekdays = {day % 7 for day in values(fields[4], 0, 7)}

    def day_matches(moment):
        by_month = moment.day in days
        by_week = moment.isoweekday() % 7 in weekdays
        if fields[2] != "*" and fields[4] != "*":
            return by_month or by_week
        return by_month and by_week

    moment = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    while True:
        if moment.month not in months or not day_matches(moment):
            moment = moment.replace(hour=0, minute=0) + timedelta(days=1)
        elif moment.hour not in hours:
            moment = moment.replace(minute=0) + timedelta(hours=1)
        elif moment.minute not in minutes:
            moment += timedelta(minutes=1)
        else:
            return moment
'''

MATCH = r'''
def match(pattern, text):
    parts, place = [], 0
    while place < len(pattern):
        char = pattern[place]
        place += 1
        if char == ".":
            test = lambda c: True
        elif char == "\\":
            test = lambda c, wanted=pattern[place]: c == wanted
            place += 1
        elif char == "[":
            end = pattern.index("]", place + 1)
            body = pattern[place:end]
            place = end + 1
            negated = body.startswith("^")
            body = body[negated:]
            ranges, at = [], 0
            while at < len(body):
                if at + 2 < len(body) and body[at + 1] == "-":
                    ranges.append((body[at], body[at + 2]))
                    at += 3
                else:
                    ranges.append((body[at], body[at]))
                    at += 1
            test = lambda c, r=ranges, n=negated: any(a <= c <= b for a, b in r) != n
        else:
            test = lambda c, wanted=char: c == wanted
        count = ""
        if place < len(pattern) and pattern[place] in "*+?":
            count = pattern[place]
            place += 1
        parts.append((test, count))

    def skip(states):
        states = set(states)
        for state in range(len(parts)):
            if state in states and parts[state][1] in ("*", "?"):
                states.add(state + 1)
        return states

    states = skip({0})
    for char in text:
        following = set()
        for state in states:
            if state < len(parts) and parts[state][0](char):
                following.add(state + 1)
                if parts[state][1] in ("*", "+"):
                    following.add(state)
        # A part begun with + may end or go on; begun again it is as if it were *.
        states = skip({s for s in following if s == len(parts) or parts[s][1] != "+"} | {
            s for s in following if s < len(parts) and parts[s][1] == "+"
        })
    return len(parts) in states
'''

INTERVAL_SET = r'''
class IntervalSet:
    def __init__(self):
        self._spans = []

    def add(self, a, b):
        if a >= b:
            return
        apart = [span for span in self._spans if span[1] < a or span[0] > b]
        near = [span for span in self._spans if span[1] >= a and span[0] <= b]
        low = min([a] + [span[0] for span in near])
        high = max([b] + [span[1] for span in near])
        self._spans = sorted(apart + [(low, high)])

    def remove(self, a, b):
        if a >= b:
            return
        left = []
        for low, high in self._spans:
            left += [(low, min(high, a)), (max(low, b), high)]
        self._spans = [(low, high) for low, high in left if low < high]

    def contains(self, x):
        return any(low <= x < high for low, high in self._spans)

    def total(self):
        return sum(high - low for low, high in self._spans)

    def intervals(self):
        return list(self._spans)
'''

PARSE_CSV = r'''
def parse_csv(text):
    rows, row, field, quoted, place = [], [], "", False, 0
    while place < len(text):
        char = text[place]
        place += 1
        if quoted:
            if char != '"':
                field += char
            elif text[place:place + 1] == '"':
                field += '"'
                place += 1
            else:
                quoted = False
        elif char == '"' and not field:
            quoted = True
        elif char == ",":
            row.append(field)
            field = ""
        elif char == "\n" or text[place - 1:place + 1] == "\r\n":
            place += char == "\r"
            rows.append(row + [field])
            row, field = [], ""
        else:
            field += char
    if text and not text.endswith("\n"):
        rows.append(row + [field])
    return rows
'''

NUMBER_TO_WORDS = r'''
SMALL = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen").split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()

def number_to_words(n):
    def below_hundred(n):
        if n < 20:
            return SMALL[n]
        return TENS[n // 10] + ("-" + SMALL[n % 10] if n % 10 else "")

    def below_thousand(n):
        if n < 100:
            return below_hundred(n)
        rest = " and " + below_hundred(n % 100) if n % 100 else ""
        return SMALL[n // 100] + " hundred" + rest

    if n == 0:
        return "zero"
    words = []
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= size:
            words.append(below_thousand(n // size) + " " + name)
            n %= size
    if n:
        words.append(("and " if words and n < 100 else "") + below_thousand(n))
    return " ".join(words)
'''

APPLY_PATCH = r'''
import copy

def apply_patch(document, operations):
    root = {"": copy.deepcopy(document)}

    def parts(path):
        if path and not path.startswith("/"):
            raise ValueError(path)
        return [""] + [p.replace("~1", "/").replace("~0", "~") for p in path.split("/")[1:]]

    def index(items, key, last):
        if not key.isdigit() or int(key) > last:
            raise ValueError(key)
        return int(key)

    def child(parent, key):
        if isinstance(parent, list):
            return parent[index(parent, key, len(parent) - 1)]
        if isinstance(parent, dict) and key in parent:
            return parent[key]
        raise ValueError(key)

    def parent_of(path):
        *above, key = parts(path)
        node = root
        for step in above:
            node = child(node, step)
        return node, key

    def get(path):
        return child(*parent_of(path))

    def add(path, value):
        parent, key = parent_of(path)
        if isinstance(parent, list):
            parent.insert(len(parent) if key == "-" else index(parent, key, len(parent)), value)
        elif isinstance(parent, dict):
            parent[key] = value
        else:
            raise ValueError(path)

    def remove(path):
        parent, key = parent_of(path)
        value = child(parent, key)
        del parent[int(key) if isinstance(parent, list) else key]
        return value

    for operation in operations:
        try:
            kind, path = operation["op"], operation["path"]
            if kind == "add":
                add(path, copy.deepcopy(operation["value"]))
            elif kind == "remove":
                remove(path)
            elif kind == "replace":
                parent, key = parent_of(path)
                child(parent, key)
                parent[int(key) if isinstance(parent, list) else key] = copy.deepcopy(operation["value"])
            elif kind == "move":
                add(path, remove(operation["from"]))
            elif kind == "copy":
                add(path, copy.deepcopy(get(operation["from"])))
            elif kind == "test":
                if get(path) != operation["value"]:
                    raise ValueError(path)
            else:
                raise ValueError(kind)
        except KeyError as error:
            raise ValueError(str(error)) from error
    return root[""]
'''

SKYLINE = r'''
import heapq

def skyline(buildings):
    events = sorted([(left, -height, right) for left, right, height in buildings]
                    + [(right, 0, 0) for _, right, _ in buildings])
    live, points, place = [], [], 0
    while place < len(events):
        x = events[place][0]
        while place < len(events) and events[place][0] == x:
            _, height, right = events[place]
            if height:
                heapq.heappush(live, (height, right))
            place += 1
        while live and live[0][1] <= x:
            heapq.heappop(live)
        top = -live[0][0] if live else 0
        if not points or points[-1][1] != top:
            points.append((x, top))
    return points
'''

SLIDING_MEDIAN = r'''
from bisect import bisect_left, insort
from collections import deque

class SlidingMedian:
    def __init__(self, k):
        self._k, self._window, self._sorted = k, deque(), []

    def add(self, x):
        self._window.append(x)
        insort(self._sorted, x)
        if len(self._window) > self._k:
            del self._sorted[bisect_left(self._sorted, self._window.popleft())]
        count = len(self._sorted)
        return (self._sorted[(count - 1) // 2] + self._sorted[count // 2]) / 2
'''

DECIMAL_EXPANSION = r'''
def decimal_expansion(n, d):
    if d == 0:
        raise ZeroDivisionError
    sign = "-" if n * d < 0 else ""
    whole, rest = divmod(abs(n), abs(d))
    digits, seen = "", {}
    while rest and rest not in seen:
        seen[rest] = len(digits)
        digit, rest = divmod(rest * 10, abs(d))
        digits += str(digit)
    if rest:
        digits = digits[:seen[rest]] + "(" + digits[seen[rest]:] + ")"
    return sign + str(whole) + ("." + digits if digits else "")
'''

SATISFIES = r'''
import re

def satisfies(version, requirement):
    def key(text):
        numbers, _, before = text.partition("-")
        release = tuple(map(int, numbers.split(".")))
        labels = tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in before.split("."))
        return release, not before, labels if before else ()

    ours = key(version)

    def holds(comparator):
        sign, text = re.fullmatch(r"([<>]=?|[=^~]?)(.*)", comparator).groups()
        wanted = key(text)
        if sign == "^":
            size = next((i for i, number in enumerate(wanted[0]) if number), 2) + 1
            return ours >= wanted and ours[0][:size] == wanted[0][:size]
        if sign == "~":
            return ours >= wanted and ours[0][:2] == wanted[0][:2]
        return {"": ours == wanted, "=": ours == wanted, "<": ours < wanted, "<=": ours <= wanted,
                ">": ours > wanted, ">=": ours >= wanted}[sign]

    return any(all(map(holds, group.split())) for group in requirement.split("||"))
'''

GLOB_MATCH = r'''
import re
from functools import lru_cache

def glob_match(pattern, path):
    found = re.search(r"\{([^{}]*)\}", pattern)
    if found:
        return any(glob_match(pattern[:found.start()] + choice + pattern[found.end():], path)
                   for choice in found.group(1).split(","))

    def one(part, name):
        parts = {"*": ".*", "?": "."}
        return re.fullmatch("".join(parts.get(c, re.escape(c)) for c in part), name, re.S) is not None

    globs, names = pattern.split("/"), path.split("/")

    @lru_cache(None)
    def matches(i, j):
        if i == len(globs):
            return j == len(names)
        if globs[i] == "**":
            return matches(i + 1, j) or (j < len(names) and matches(i, j + 1))
        return j < len(names) and one(globs[i], names[j]) and matches(i + 1, j + 1)

    return matches(0, 0)
'''

JUSTIFY = r'''
def justify(words, width):
    rows = []
    for word in words:
        if rows and sum(map(len, rows[-1])) + len(rows[-1]) + len(word) <= width:
            rows[-1].append(word)
        else:
            rows.append([word])
    lines = []
    for number, row in enumerate(rows):
        if number == len(rows) - 1 or len(row) == 1:
            lines.append(" ".join(row).ljust(width))
            continue
        each, more = divmod(width - sum(map(len, row)), len(row) - 1)
        line = row[0]
        for gap, word in enumerate(row[1:]):
            line += " " * (each + (gap < more)) + word
        lines.append(line)
    return lines
'''

CHEAPEST = r'''
import heapq

def cheapest(n, edges, start, goal, free):
    out = [[] for _ in range(n)]
    for a, b, cost in edges:
        out[a].append((b, cost))
    queue, done = [(0, start, 0)], set()
    while queue:
        cost, node, used = heapq.heappop(queue)
        if (node, used) in done:
            continue
        done.add((node, used))
        if node == goal:
            return cost
        for following, price in out[node]:
            heapq.heappush(queue, (cost + price, following, used))
            if used < free:
                heapq.heappush(queue, (cost, following, used + 1))
    return None
'''

SOLUTIONS = [
    EVALUATE,
    CRON_NEXT,
    MATCH,
    INTERVAL_SET,
    PARSE_CSV,
    NUMBER_TO_WORDS,
    APPLY_PATCH,
    SKYLINE,
    SLIDING_MEDIAN,
    DECIMAL_EXPANSION,
    SATISFIES,
    GLOB_MATCH,
    JUSTIFY,
    CHEAPEST,
]
