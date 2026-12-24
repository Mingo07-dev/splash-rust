"""Coding items: a function to write, run against asserts the prompt does not show.

``EARLIER`` are the ten of the MingoDev Suite (see ``items_italian``), unchanged; ``HARDER`` are
new, with a solution of each in ``reference_solutions.py`` that the tests run.
"""

from __future__ import annotations

from checks import run_code
from items import Item, asked

EARLIER = [
    (
        "is_palindrome(s) returns True if s is a palindrome ignoring case and every non-alphanumeric character.",
        "assert is_palindrome('A man, a plan, a canal: Panama')\n"
        "assert not is_palindrome('race a car')\nassert is_palindrome('')\n",
    ),
    (
        "roman_to_int(s) converts a Roman numeral (I..MMMCMXCIX) to an int.",
        "assert roman_to_int('MCMXCIV') == 1994\nassert roman_to_int('LVIII') == 58\nassert roman_to_int('IX') == 9\n",
    ),
    (
        "merge_intervals(xs) takes a list of [start, end] pairs and returns the merged, "
        "sorted list; touching intervals merge.",
        "assert merge_intervals([[8,10],[1,3],[2,6],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
        "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []\n",
    ),
    (
        "class LRU(capacity) with get(key) returning the value or -1 and put(key, value); "
        "put evicts the least recently used key when full.",
        "c = LRU(2)\nc.put(1, 1)\nc.put(2, 2)\nassert c.get(1) == 1\nc.put(3, 3)\n"
        "assert c.get(2) == -1\nc.put(4, 4)\nassert c.get(1) == -1\n"
        "assert c.get(3) == 3\nassert c.get(4) == 4\n",
    ),
    (
        "flatten(xs) flattens arbitrarily nested lists into one flat list.",
        "assert flatten([1,[2,[3,[4]],5],[]]) == [1,2,3,4,5]\nassert flatten([]) == []\n",
    ),
    (
        "most_common_word(text) returns the most frequent lowercase word (letters only); "
        "ties go to the alphabetically first word.",
        "assert most_common_word('b a B a c') == 'a'\nassert most_common_word('Dog cat. dog, CAT!') == 'cat'\n",
    ),
    (
        "parse_duration(s) turns strings like '1h30m15s', '45m', '2h' or '10s' into seconds.",
        "assert parse_duration('1h30m15s') == 5415\nassert parse_duration('45m') == 2700\n"
        "assert parse_duration('2h') == 7200\nassert parse_duration('10s') == 10\n",
    ),
    (
        "rle_encode(s) run-length encodes 'aaabcc' as 'a3b1c2'; rle_decode reverses it "
        "(counts may have several digits).",
        "assert rle_encode('aaabcc') == 'a3b1c2'\nassert rle_decode('a3b1c2') == 'aaabcc'\n"
        "assert rle_decode(rle_encode('x'*12+'y')) == 'x'*12+'y'\nassert rle_encode('') == ''\n",
    ),
    (
        "balanced(s) returns True when the brackets ()[]{} in s are balanced; other characters are ignored.",
        "assert balanced('a(b[c]{d}e)f')\nassert not balanced('([)]')\n"
        "assert not balanced('((')\nassert balanced('')\n",
    ),
    (
        "nth_prime(n) returns the n-th prime, 1-indexed (nth_prime(1) == 2).",
        "assert nth_prime(1) == 2\nassert nth_prime(6) == 13\nassert nth_prime(1000) == 7919\n",
    ),
]

HARDER = [
    (
        "evaluate(text) returns the value of an arithmetic expression, without using eval, exec or ast. "
        "It knows decimal numbers, the binary operators + - * / and **, unary + and -, parentheses and "
        "spaces. ** is right-associative and binds tighter than a sign on its left, so -2**2 is -4, and "
        "takes a sign on its right, so 2**-1 is 0.5. A malformed or empty expression raises ValueError "
        "and a division by zero raises ZeroDivisionError.",
        """
def raises(error, text):
    try:
        evaluate(text)
    except error:
        return True
    return False

assert evaluate('2+3*4') == 14
assert evaluate('-2**2') == -4
assert evaluate('2**3**2') == 512
assert evaluate('2**-1') == 0.5
assert evaluate('(1 + 2) * -3') == -9
assert evaluate('8/4/2') == 1
assert evaluate('10 - 4 - 3') == 3
assert evaluate('--3') == 3
assert evaluate('1.5*2') == 3
assert evaluate('2*-3**2') == -18
assert evaluate('((7))') == 7
assert all(raises(ValueError, text) for text in ('', '  ', '2+', '(1', '1)', '1 2', '2**', '1+*2', ')(', 'abc', '()'))
assert raises(ZeroDivisionError, '1/(2-2)')
""",
    ),
    (
        "cron_next(expression, after) takes a cron expression of five fields (minute, hour, day of month, "
        "month, day of week) and a datetime.datetime, and returns the first datetime strictly after it "
        "that matches, with second and microsecond 0. A field is a comma-separated list whose parts are "
        "*, a number, a range a-b, or * or a range followed by a step /n. Days of the week go from 0 to 7 "
        "and both 0 and 7 are Sunday. When neither the day of month nor the day of week is *, a day that "
        "matches either of the two is enough. A date years ahead must be found within two seconds.",
        """
from datetime import datetime as D
assert cron_next('*/15 * * * *', D(2026, 1, 1, 10, 7, 30)) == D(2026, 1, 1, 10, 15)
assert cron_next('*/15 * * * *', D(2026, 1, 1, 10, 15)) == D(2026, 1, 1, 10, 30)
assert cron_next('0 9 * * 1-5', D(2026, 1, 2, 9, 0)) == D(2026, 1, 5, 9, 0)
assert cron_next('30 4 1,15 * 5', D(2026, 1, 2, 5, 0)) == D(2026, 1, 9, 4, 30)
assert cron_next('30 4 1,15 * 5', D(2026, 1, 9, 5, 0)) == D(2026, 1, 15, 4, 30)
assert cron_next('0 0 29 2 *', D(2025, 1, 1)) == D(2028, 2, 29)
assert cron_next('5-20/5 22 * 12 0', D(2026, 12, 1)) == D(2026, 12, 6, 22, 5)
assert cron_next('5-20/5 22 * 12 0', D(2026, 12, 6, 22, 20)) == D(2026, 12, 13, 22, 5)
assert cron_next('0 12 * * 7', D(2026, 1, 1)) == D(2026, 1, 4, 12, 0)
assert cron_next('59 23 31 12 *', D(2026, 12, 31, 23, 59)) == D(2027, 12, 31, 23, 59)
""",
    ),
    (
        "match(pattern, text) returns True when the whole text matches a small regular expression, without "
        "using the re module. A pattern is made of literal characters, . for any character, classes such "
        "as [abc], [a-z0-9] and [^x], and \\ to take the next character literally; after any of these, * "
        "means zero or more, + one or more and ? zero or one. It must stay fast on patterns such as "
        "'a*' * 20 + 'b' against 'a' * 40.",
        r"""
assert match('abc', 'abc') and not match('abc', 'abcd') and not match('abc', 'xabc')
assert match('', '') and not match('', 'a')
assert match('a.c', 'axc') and not match('a.c', 'ac')
assert match('ab*c', 'ac') and match('ab*c', 'abbbc')
assert match('ab+c', 'abc') and not match('ab+c', 'ac')
assert match('colou?r', 'color') and match('colou?r', 'colour') and not match('colou?r', 'colouur')
assert match('[a-c]+[0-9]?', 'abca7') and not match('[a-c]+[0-9]?', 'abd')
assert match('[^x]*x', 'aaax') and not match('[^x]*x', 'aaxx')
assert match(r'\*\.', '*.') and not match(r'\*\.', '**')
assert match(r'\d', 'd')
assert match('.*a.*b.*', 'xxaxxbxx') and not match('.*a.*b.*', 'bbbaaa')
assert not match('a*' * 20 + 'b', 'a' * 40)
""",
    ),
    (
        "class IntervalSet holds integers as half-open intervals [a, b). add(a, b) and remove(a, b) put in "
        "and take out an interval and do nothing when a >= b; contains(x) tells whether an integer is in; "
        "total() is the count of integers in the set; intervals() is the sorted list of its (a, b) tuples, "
        "with overlapping and touching ones merged. Bounds may be as large as 10**15.",
        """
s = IntervalSet()
assert s.intervals() == [] and s.total() == 0 and not s.contains(0)
s.add(1, 5); s.add(10, 15)
assert s.intervals() == [(1, 5), (10, 15)] and s.total() == 9
s.add(5, 7)
assert s.intervals() == [(1, 7), (10, 15)]
s.add(6, 11)
assert s.intervals() == [(1, 15)]
s.remove(3, 4)
assert s.intervals() == [(1, 3), (4, 15)]
assert s.contains(2) and not s.contains(3) and s.contains(4) and not s.contains(15)
s.remove(0, 2); s.remove(14, 99); s.add(9, 9); s.add(9, 2); s.remove(8, 8)
assert s.intervals() == [(2, 3), (4, 14)]
s.add(-10**15, 10**15)
assert s.total() == 2 * 10**15 and s.intervals() == [(-10**15, 10**15)]
s.remove(-10**15, 10**15)
assert s.intervals() == [] and s.total() == 0
""",
    ),
    (
        "parse_csv(text) parses CSV text into a list of rows, each a list of strings, without using the csv "
        "module. Fields are separated by commas. A field may be enclosed in double quotes: it can then "
        "hold commas and line breaks, kept as they are, and a doubled quote stands for one quote. Rows end "
        "with \\n or \\r\\n; a line break at the very end of the text adds no row. Empty text gives [] and "
        "an empty line gives a row with one empty string.",
        r'''
assert parse_csv('') == []
assert parse_csv('a,b,c') == [['a', 'b', 'c']]
assert parse_csv('a,b\n1,2\n') == [['a', 'b'], ['1', '2']]
assert parse_csv('a,b\r\n1,2\r\n') == [['a', 'b'], ['1', '2']]
assert parse_csv('"x, y",z') == [['x, y', 'z']]
assert parse_csv('"he said ""hi""",1') == [['he said "hi"', '1']]
assert parse_csv('"line 1\nline 2",2\n3,4') == [['line 1\nline 2', '2'], ['3', '4']]
assert parse_csv('"a\r\nb"\n') == [['a\r\nb']]
assert parse_csv(',\n') == [['', '']]
assert parse_csv('a\n\nb') == [['a'], [''], ['b']]
assert parse_csv('"",x,""') == [['', 'x', '']]
assert parse_csv(' a , b ') == [[' a ', ' b ']]
''',
    ),
    (
        "number_to_words(n) writes an integer, 0 <= n < 10**12, in British English words: a hyphen in "
        "numbers such as twenty-one, 'and' after 'hundred' when tens or units follow it, and 'and' before "
        "a last group below one hundred when something larger comes before it. No commas. So 1005 is 'one "
        "thousand and five' and 1234567 is 'one million two hundred and thirty-four thousand five hundred "
        "and sixty-seven'.",
        """
expected = {
    0: 'zero', 5: 'five', 13: 'thirteen', 21: 'twenty-one', 40: 'forty', 100: 'one hundred',
    105: 'one hundred and five', 999: 'nine hundred and ninety-nine', 1000: 'one thousand',
    1005: 'one thousand and five', 1100: 'one thousand one hundred',
    2013: 'two thousand and thirteen', 1000100: 'one million one hundred',
    1013000: 'one million thirteen thousand',
    1234567: 'one million two hundred and thirty-four thousand five hundred and sixty-seven',
    100000000007: 'one hundred billion and seven',
    12000345000: 'twelve billion three hundred and forty-five thousand',
}
for n, words in expected.items():
    assert number_to_words(n) == words, n
""",
    ),
    (
        "apply_patch(document, operations) applies a JSON Patch (RFC 6902) to a document made of dicts, "
        "lists and plain values. The operations are dicts with op one of add, remove, replace, move, copy "
        "and test, with path, and value or from where the RFC asks for them. Paths are JSON Pointers: ~1 "
        "stands for / and ~0 for ~, '-' is the end of a list, and '' is the whole document. It returns the "
        "new document and leaves the given one unchanged; any operation that cannot be applied, or a test "
        "that does not hold, raises ValueError.",
        """
def fails(document, *operations):
    try:
        apply_patch(document, list(operations))
    except ValueError:
        return True
    return False

doc = {'a': [1, 2, 3], 'b': {'c/d': 1, 'e~f': 2}}
assert apply_patch(doc, []) == doc
assert apply_patch(doc, [{'op': 'add', 'path': '/a/1', 'value': 9}])['a'] == [1, 9, 2, 3]
assert apply_patch(doc, [{'op': 'add', 'path': '/a/-', 'value': 4}])['a'] == [1, 2, 3, 4]
assert apply_patch(doc, [{'op': 'replace', 'path': '/b/c~1d', 'value': 7}])['b'] == {'c/d': 7, 'e~f': 2}
assert apply_patch(doc, [{'op': 'remove', 'path': '/b/e~0f'}])['b'] == {'c/d': 1}
assert apply_patch(doc, [{'op': 'move', 'from': '/a/0', 'path': '/a/2'}])['a'] == [2, 3, 1]
assert apply_patch(doc, [{'op': 'replace', 'path': '', 'value': [1]}]) == [1]
copied = apply_patch(doc, [
    {'op': 'copy', 'from': '/a', 'path': '/z'},
    {'op': 'add', 'path': '/z/0', 'value': 0},
    {'op': 'test', 'path': '/a', 'value': [1, 2, 3]},
])
assert copied['z'] == [0, 1, 2, 3] and copied['a'] == [1, 2, 3]
assert fails(doc, {'op': 'test', 'path': '/a/0', 'value': 2})
assert fails(doc, {'op': 'remove', 'path': '/x'})
assert fails(doc, {'op': 'replace', 'path': '/x', 'value': 1})
assert fails(doc, {'op': 'add', 'path': '/a/9', 'value': 1})
assert fails(doc, {'op': 'add', 'path': '/x/y', 'value': 1})
assert fails(doc, {'op': 'add', 'path': '/a/0', 'value': 5}, {'op': 'test', 'path': '/a/0', 'value': 1})
assert doc == {'a': [1, 2, 3], 'b': {'c/d': 1, 'e~f': 2}}
""",
    ),
    (
        "skyline(buildings) takes a list of (left, right, height) tuples and returns the outline of the "
        "buildings seen from afar: the sorted list of (x, height) tuples where the outline's height "
        "changes, with height 0 where it falls to the ground and no two successive points of equal "
        "height. It must handle 20,000 buildings in a few seconds.",
        """
assert skyline([]) == []
assert [tuple(p) for p in skyline([(2, 9, 10), (3, 7, 15), (5, 12, 12), (15, 20, 10), (19, 24, 8)])] == [
    (2, 10), (3, 15), (7, 12), (12, 0), (15, 10), (20, 8), (24, 0)]
assert [tuple(p) for p in skyline([(0, 2, 3), (2, 5, 3)])] == [(0, 3), (5, 0)]
assert [tuple(p) for p in skyline([(1, 2, 1), (1, 2, 2), (1, 2, 3)])] == [(1, 3), (2, 0)]
assert [tuple(p) for p in skyline([(1, 5, 2), (2, 3, 2)])] == [(1, 2), (5, 0)]
assert [tuple(p) for p in skyline([(1, 3, 4), (3, 6, 2)])] == [(1, 4), (3, 2), (6, 0)]
many = [(i, i + 20000, i + 1) for i in range(20000)]
points = [tuple(p) for p in skyline(many)]
assert points[:2] == [(0, 1), (1, 2)] and points[-1] == (39999, 0) and len(points) == 20001
""",
    ),
    (
        "class SlidingMedian(k): add(x) takes the next number and returns, as a float, the median of the "
        "last k numbers added (of all of them while there are fewer than k); the median of an even count "
        "is the mean of the two middle ones. 100,000 calls with k = 1001 must take a few seconds.",
        """
m = SlidingMedian(3)
assert [m.add(x) for x in (5, 1, 3, 8, 8, -2)] == [5.0, 3.0, 3.0, 3.0, 8.0, 8.0]
m = SlidingMedian(4)
assert [m.add(x) for x in (4, 4, 1, 9, 2, 2, 2)] == [4.0, 4.0, 4.0, 4.0, 3.0, 2.0, 2.0]
m = SlidingMedian(1)
got = [m.add(x) for x in (7, 7, 0.5)]
assert got == [7.0, 7.0, 0.5] and all(isinstance(x, float) for x in got)
m = SlidingMedian(1001)
last = [m.add((i * 7919) % 100003) for i in range(100000)][-1]
window = sorted((i * 7919) % 100003 for i in range(100000 - 1001, 100000))
assert last == window[500]
""",
    ),
    (
        "decimal_expansion(n, d) returns the exact decimal expansion of the fraction n/d of two integers as "
        "a string, with the repeating digits in parentheses: 1/6 gives '0.1(6)', 1/2 gives '0.5', 4/2 "
        "gives '2' and -1/3 gives '-0.(3)'. d = 0 raises ZeroDivisionError.",
        """
assert decimal_expansion(1, 6) == '0.1(6)'
assert decimal_expansion(1, 2) == '0.5'
assert decimal_expansion(4, 2) == '2'
assert decimal_expansion(-1, 3) == '-0.(3)'
assert decimal_expansion(22, 7) == '3.(142857)'
assert decimal_expansion(1, -8) == '-0.125'
assert decimal_expansion(-7, -2) == '3.5'
assert decimal_expansion(0, -5) == '0'
assert decimal_expansion(1, 12) == '0.08(3)'
assert len(decimal_expansion(1, 97)) == 4 + 96
assert decimal_expansion(10**20, 3) == '3' * 20 + '.(3)'
try:
    decimal_expansion(1, 0)
except ZeroDivisionError:
    pass
else:
    raise AssertionError
""",
    ),
    (
        "satisfies(version, requirement) tells whether a semantic version meets a requirement. Versions are "
        "MAJOR.MINOR.PATCH with an optional -prerelease, ordered by the precedence rules of SemVer 2.0. A "
        "requirement is one or more groups separated by ||, of which one must hold; a group is one or more "
        "comparators separated by spaces, which must all hold; a comparator is a version after =, >, >=, "
        "<, <=, ^ (at least it, and no change of its leftmost non-zero number), ~ (at least it, with the "
        "same major and minor), or on its own, which means =.",
        """
true = [
    ('1.2.3', '1.2.3'), ('1.2.3', '=1.2.3'), ('1.9.0', '^1.2.0'), ('0.2.5', '^0.2.3'), ('0.0.3', '^0.0.3'),
    ('1.2.9', '~1.2.3'), ('1.0.0-alpha.2', '<1.0.0-alpha.10'), ('1.0.0-alpha.1', '<1.0.0-alpha.beta'),
    ('1.0.0-rc.1', '<1.0.0'), ('1.0.0-alpha', '<1.0.0-alpha.1'), ('1.10.0', '>1.9.0 <2.0.0'),
    ('3.1.0', '^1.0.0 || ^3.0.0'), ('1.0.0', '<=1.0.0'), ('1.0.0-beta', '>1.0.0-alpha.9'),
]
false = [
    ('1.2.4', '1.2.3'), ('2.0.0', '^1.2.0'), ('1.1.9', '^1.2.0'), ('0.3.0', '^0.2.3'), ('0.0.4', '^0.0.3'),
    ('1.3.0', '~1.2.3'), ('1.2.2', '~1.2.3'), ('1.0.0', '<1.0.0-rc.1'), ('2.0.0', '>1.9.0 <2.0.0'),
    ('2.5.0', '^1.0.0 || ^3.0.0'), ('1.0.0-rc.1', '>=1.0.0'),
]
assert [pair for pair in true if not satisfies(*pair)] == []
assert [pair for pair in false if satisfies(*pair)] == []
""",
    ),
    (
        "glob_match(pattern, path) tells whether a whole path matches a glob, without using fnmatch, glob or "
        "pathlib. * matches any run of characters except /, possibly empty; ? one character except /; ** "
        "as a whole component matches any number of components, also none; {a,b,c} any of the "
        "alternatives, which hold no braces; every other character stands for itself.",
        """
true = [
    ('src/**/*.rs', 'src/main.rs'), ('src/**/*.rs', 'src/a/b/c.rs'), ('**/x', 'x'), ('**/x', 'a/b/x'),
    ('a/**', 'a/b/c'), ('file?.txt', 'file1.txt'), ('*.{png,jpg}', 'a.jpg'), ('a/*/c', 'a/bb/c'),
    ('{src,test}/*.py', 'test/a.py'), ('*', 'abc'), ('a/**/b', 'a/b'), ('a+b(1).txt', 'a+b(1).txt'),
    ('**/d/**/e', 'a/d/b/c/e'), ('a*b*c', 'aXbYbZc'),
]
false = [
    ('*.rs', 'src/a.rs'), ('file?.txt', 'file/.txt'), ('*.{png,jpg}', 'a.gif'), ('a.b', 'axb'),
    ('a/**/b', 'ab'), ('a/*/c', 'a/b/b/c'), ('**/x', 'ax'), ('a?', 'a'), ('src/*.rs', 'src/a.rsx'),
]
assert [pair for pair in true if not glob_match(*pair)] == []
assert [pair for pair in false if glob_match(*pair)] == []
""",
    ),
    (
        "justify(words, width) sets words into fully justified lines of exactly width characters and "
        "returns the list of lines. Each line takes as many words as fit with one space between them. The "
        "spaces left over are shared as evenly as possible between the gaps, the leftmost gaps taking one "
        "more when they do not divide evenly. The last line, and a line with one word, are "
        "left-justified and padded with spaces. No word is longer than width.",
        """
assert justify(['This', 'is', 'an', 'example', 'of', 'text', 'justification.'], 16) == [
    'This    is    an', 'example  of text', 'justification.  ']
assert justify(['What', 'must', 'be', 'acknowledgment', 'shall', 'be'], 16) == [
    'What   must   be', 'acknowledgment  ', 'shall be        ']
assert justify(['a'], 3) == ['a  ']
assert justify([], 5) == []
assert justify(['a', 'b', 'c', 'd', 'e'], 6) == ['a  b c', 'd e   ']
assert justify(['ab', 'cd'], 5) == ['ab cd']
assert justify(['abc', 'de', 'f'], 3) == ['abc', 'de ', 'f  ']
""",
    ),
    (
        "cheapest(n, edges, start, goal, free) works on a directed graph with nodes 0 to n - 1 and edges "
        "(from, to, cost) with costs >= 0. It returns the least total cost of going from start to goal "
        "when up to free of the edges crossed can be taken at no cost, or None when goal cannot be "
        "reached. It must handle 2,000 nodes, 10,000 edges and free = 10 in a few seconds.",
        """
edges = [(0, 1, 5), (1, 2, 5), (0, 2, 20), (2, 3, 1), (4, 0, 1)]
assert cheapest(5, edges, 0, 3, 0) == 11
assert cheapest(5, edges, 0, 3, 1) == 1
assert cheapest(5, edges, 0, 3, 2) == 0
assert cheapest(5, edges, 0, 3, 9) == 0
assert cheapest(5, edges, 0, 4, 3) is None
assert cheapest(5, edges, 2, 2, 0) == 0
assert cheapest(3, [(0, 1, 4), (0, 1, 2), (1, 2, 3), (1, 1, 0)], 0, 2, 0) == 5
assert cheapest(4, [(0, 1, 1), (1, 3, 9), (0, 2, 4), (2, 3, 4)], 0, 3, 1) == 1
jumps = [(i, min(i + 100, 1999), 50) for i in range(2000)]
edges = [(i, i + 1, i % 7 + 1) for i in range(1999)] + jumps * 4
assert cheapest(2000, edges, 0, 1999, 10) == 500
""",
    ),
]


def items() -> list[Item]:
    return [
        Item(f"code{number}", "coding", asked(_prompt(spec)), _passes(asserts))
        for number, (spec, asserts) in enumerate(EARLIER + HARDER, start=1)
    ]


def _prompt(spec: str) -> str:
    return (
        f"Write a Python function or class: {spec} Use only the standard library. "
        "Reply with one ```python code block, no tests."
    )


def _passes(asserts: str):
    return lambda answer: run_code(answer.text, asserts)
