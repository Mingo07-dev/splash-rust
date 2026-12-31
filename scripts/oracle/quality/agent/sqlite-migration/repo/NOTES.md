# From version 1 to version 2

- `authors` held names separated by `;`, with spaces around some. Every name becomes one row of the new
  table `authors`, once, whatever the number of its books. Empty names are dropped; a name written twice
  in the same book counts once, at its first place. `position` starts at 1.
- `price` was in euros; `price_cents` is the nearest cent (`19.99` is 1999). No price stays no price.
- `lent_to` becomes a row of `loans`, unless it is NULL or blank.
- Books keep their ids. A book whose title is blank is an error: raise `ValueError` with its id in the
  message.
