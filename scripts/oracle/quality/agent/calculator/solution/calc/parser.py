import math

from .errors import CalcError
from .tokens import tokens

BINDING = {"+": 1, "-": 1, "*": 2, "/": 2, "%": 2, "^": 4}
UNARY = 3


def evaluate(text, variables=None):
    parser = Parser(tokens(text), variables or {})
    value = parser.expression(0)
    parser.expect("")
    return value


class Parser:
    def __init__(self, found, variables):
        self.found, self.variables, self.at = found, variables, 0

    def take(self):
        token = self.found[self.at]
        self.at += 1
        return token

    def expect(self, sign):
        _, value, position = self.take()
        if value != sign:
            raise CalcError("unexpected token", position)

    def expression(self, least):
        value = self.operand()
        while True:
            _, sign, position = self.found[self.at]
            if BINDING.get(sign, 0) <= least:
                return value
            self.take()
            right = self.expression(BINDING[sign] - (sign == "^"))
            value = apply(sign, value, right, position)

    def operand(self):
        kind, value, position = self.take()
        if kind == "number":
            return float(value)
        if value in ("-", "+") and kind == "sign":
            inner = self.expression(UNARY)
            return -inner if value == "-" else inner
        if value == "(":
            inner = self.expression(0)
            self.expect(")")
            return inner
        if kind == "name":
            if value in ("min", "max", "sqrt", "abs"):
                return self.call(value, position)
            if value in self.variables:
                return self.variables[value]
            raise CalcError("unknown name", position)
        raise CalcError("unexpected token", position)

    def call(self, name, position):
        if self.found[self.at][1] != "(":
            raise CalcError("a function needs its arguments", position)
        self.take()
        arguments = []
        if self.found[self.at][1] == ")":
            raise CalcError("no arguments", position)
        arguments.append(self.expression(0))
        while self.found[self.at][1] == ",":
            self.take()
            arguments.append(self.expression(0))
        self.expect(")")
        if name in ("min", "max"):
            return {"min": min, "max": max}[name](arguments)
        if len(arguments) != 1:
            raise CalcError("one argument expected", position)
        if name == "abs":
            return abs(arguments[0])
        if arguments[0] < 0:
            raise CalcError("square root of a negative number", position)
        return math.sqrt(arguments[0])


def apply(sign, left, right, position):
    if sign == "+":
        return left + right
    if sign == "-":
        return left - right
    if sign == "*":
        return left * right
    if sign == "^":
        return left**right
    if right == 0:
        raise CalcError("division by zero", position)
    return left / right if sign == "/" else left % right
