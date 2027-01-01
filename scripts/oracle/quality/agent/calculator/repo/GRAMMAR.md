# The language of calc

- Numbers: `3`, `3.5`, `.5`, `2e3`, `2.5E-1`. Whole results are returned as they come (a float is fine).
- `+ - * /` and `%` (Python's remainder), `^` for powers. `^` binds tightest and to the right:
  `2^3^2` is 512. The others bind to the left.
- Unary minus and plus bind less than `^` and more than `*`: `-2^2` is -4, `2^-1` is 0.5, `--3` is 3.
- Names: variables given to `evaluate(text, variables)`; functions `min`, `max` (one argument or more),
  `sqrt`, `abs` (exactly one).
- `CalcError`, whose `position` is the index of the first character of the offending token (the length of
  the text if it ends too early), for: a character that is not in the language, a token out of place, an
  unknown name, a wrong number of arguments (position of the function's name), a division or remainder by
  zero (position of the operator), a square root of a negative number (position of the function's name).
