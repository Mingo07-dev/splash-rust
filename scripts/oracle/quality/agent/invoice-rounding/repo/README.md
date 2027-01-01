# billing

- A line's net is quantity x unit price, less the line's discount in percent, rounded to the cent.
- Halves of a cent are rounded away from zero, also for credit notes (negative quantities).
- VAT is computed once per rate, on the sum of the rounded nets of that rate, then rounded.
- The total is the sum of all nets and of the VAT of every rate.
- Prices come from JSON, as strings or as numbers: `0.285` means exactly 0.285.
