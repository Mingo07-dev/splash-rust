"""Maths items: one exact value on the last line of the answer.

``EARLIER`` are the twelve of the MingoDev Suite (see ``items_italian``), unchanged; ``HARDER``
are new, and the tests compute each of their answers another way, mostly by counting cases.
"""

from __future__ import annotations

from checks import last_answer_is
from items import Item, asked

EARLIER = [
    (
        "Pens cost 1.25 € each or 13.50 € for a pack of 12. What is the cheapest cost in euros for exactly 30 pens?",
        "34.5",
    ),
    (
        "A train leaves at 14:40, the trip takes 2 h 55 min and it arrives 12 minutes late. "
        "At what time (HH:MM) does it arrive?",
        "17:47",
    ),
    ("What is the sum of all integers from 1 to 200 divisible by 3 or by 5?", "9368"),
    ("A rectangle has perimeter 46 and area 120. How long is its diagonal?", "17"),
    ("1500 € earn 4 % a year, compounded yearly. How many euros after 2 years?", "1622.4"),
    ("How many days pass from 15 March 2026 to 4 July 2026?", "111"),
    (
        "Marco ha il triplo delle mele di Luca. Se Marco dà 6 mele a Luca, ne hanno lo stesso "
        "numero. Quante mele ha Marco all'inizio?",
        "18",
    ),
    ("Two fair dice are rolled. What is the probability that the sum is 8? Give a reduced fraction.", "5/36"),
    ("How many distinct arrangements of the letters of LEVEL are there?", "30"),
    (
        "A car uses 6.5 L per 100 km. Fuel costs 1.84 € per litre. What does a 340 km trip "
        "cost in euros, rounded to cents?",
        "40.66",
    ),
    ("What is the hexadecimal number 0x2F3 in decimal?", "755"),
    ("What is the greatest common divisor of 462 and 1071?", "21"),
]

HARDER = [
    ("How many integers from 1 to 10000 have a digit sum of exactly 13?", "480"),
    ("In how many ways can a 4 by 7 rectangle be tiled with 1 by 2 dominoes?", "781"),
    (
        "A fair coin is flipped until the sequence heads, tails, heads, heads appears in four "
        "consecutive flips. What is the expected number of flips?",
        "18",
    ),
    (
        "How many 5-card hands from a standard 52-card deck contain at least one card of each of the four suits?",
        "685464",
    ),
    ("What are the last three digits of 7 to the power 2026? Give them as a three-digit number.", "649"),
    (
        "Lattice paths go from (0, 0) to (8, 8) by steps of +1 in x or +1 in y. How many never visit a "
        "point with y > x + 2?",
        "8502",
    ),
    ("What is the sum of all positive divisors of 10! (10 factorial)?", "15334088"),
    ("How many triangles with integer side lengths and perimeter 60 are there, counting congruent ones once?", "75"),
    (
        "A loan of 12000 € is repaid in 36 equal monthly payments at the end of each month, at a nominal "
        "annual rate of 6 % compounded monthly. How many euros is each payment, rounded to cents?",
        "365.06",
    ),
    (
        "A bag holds 5 red, 4 blue and 3 green balls. Three are drawn without replacement. What is the "
        "probability that exactly two different colours are drawn? Give a reduced fraction.",
        "29/44",
    ),
    (
        "In how many ways can 7 different books be given to 4 children so that every child gets at least one book?",
        "8400",
    ),
    (
        "What is the smallest positive integer that leaves remainder 3 when divided by 7, 5 when divided "
        "by 11 and 7 when divided by 13?",
        "423",
    ),
    (
        "How many ordered quadruples (a, b, c, d) of integers from 0 to 8 have a + b + c + d = 20?",
        "375",
    ),
    (
        "Quanti anagrammi diversi, anche privi di significato, della parola MATEMATICA non hanno mai due A vicine?",
        "70560",
    ),
]


def items() -> list[Item]:
    return [
        Item(f"maths{number}", "maths", asked(_prompt(question)), _gives(expected))
        for number, (question, expected) in enumerate(EARLIER + HARDER, start=1)
    ]


def _prompt(question: str) -> str:
    return f"{question}\nEnd your reply with a last line of the form `ANSWER: <value>`."


def _gives(expected: str):
    return lambda answer: last_answer_is(answer.text, expected)
