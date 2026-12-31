from .errors import CalcError
from .functions import FUNCTIONS
from .tokens import tokens

BINDING = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3}


def evaluate(text, variables=None):
    parser = Parser(tokens(text), variables or {})
    value = parser.expression(0)
    return value


class Parser:
    def __init__(self, found, variables):
        self.found, self.variables, self.at = found, variables, 0

    def take(self):
        token = self.found[self.at]
        self.at += 1
        return token

    def expression(self, least):
        value = self.operand()
        while True:
            _, sign, position = self.found[self.at]
            if BINDING.get(sign, 0) <= least:
                return value
            self.take()
            right = self.expression(BINDING[sign])
            value = apply(sign, value, right, position)

    def operand(self):
        kind, value, position = self.take()
        if kind == "number":
            return float(value)
        if value == "-":
            return -self.operand()
        if value == "(":
            inner = self.expression(0)
            self.take()
            return inner
        if kind == "name":
            if self.found[self.at][1] == "(":
                self.take()
                arguments = [self.expression(0)]
                while self.take()[1] == ",":
                    arguments.append(self.expression(0))
                return FUNCTIONS[value](*arguments)
            return self.variables[value]
        raise CalcError("unexpected token", position)


def apply(sign, left, right, position):
    if sign == "+":
        return left + right
    if sign == "-":
        return left - right
    if sign == "*":
        return left * right
    if sign == "/":
        return left / right
    return left**right
