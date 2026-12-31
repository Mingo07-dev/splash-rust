# How an export is cleaned

1. Input is separated by semicolons, output by commas; both quote a field where needed. Output columns:
   `email,name,city,total,orders,last_date`, one row for each customer, sorted by email.
2. Emails are trimmed and lowercased. A row without a valid one (something, one `@`, a domain with a
   dot) is left out.
3. Names are trimmed and written with a capital first letter for every word (`Ada Neri`).
4. Amounts are either `1234.50` or Italian, `1.234,50`. `total` is a customer's sum, with two decimals
   and a dot.
5. Dates are `YYYY-MM-DD` or `DD/MM/YYYY`; `last_date` is the latest, as `YYYY-MM-DD`.
6. `orders` counts the customer's rows. `name` and `city` come from the row with the latest date; on the
   same date, from the one further down in the file.
