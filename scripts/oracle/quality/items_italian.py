"""Ten instructions in Italian, checked on form and content.

They and the first coding and maths items are the 32 tasks of the MingoDev Suite's
``mingo-local-llm`` (``optimize-model/scripts/taskset.py``, same author), unchanged.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from items import Item, asked

REGIONS = {
    "abruzzo", "basilicata", "calabria", "campania", "emilia-romagna", "emilia romagna",
    "friuli-venezia giulia", "friuli venezia giulia", "lazio", "liguria", "lombardia", "marche",
    "molise", "piemonte", "puglia", "sardegna", "sicilia", "toscana",
    "trentino-alto adige", "trentino alto adige", "umbria", "valle d'aosta", "veneto",
}


def lines(text: str) -> list[str]:
    return [line.strip() for line in text.strip().splitlines() if line.strip()]


def json_torino(text: str) -> bool:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return False
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return False
    return (
        set(data) == {"citta", "regione", "abitanti"}
        and str(data["citta"]).lower() == "torino"
        and str(data["regione"]).lower() == "piemonte"
        and isinstance(data["abitanti"], int)
        and 700_000 <= data["abitanti"] <= 1_000_000
    )


SUMMARY_TEXT = (
    "La biblioteca comunale resterà chiusa per lavori dal 3 al 20 febbraio. Durante la "
    "chiusura i prestiti scadranno automaticamente il 25 febbraio. Le restituzioni si "
    "potranno fare nella cassetta esterna, aperta giorno e notte. Al termine dei lavori "
    "la sala studio avrà quaranta posti in più e un nuovo impianto di climatizzazione."
)

ITALIAN = [
    (
        "Elenca esattamente 5 regioni italiane, una per riga, senza numeri né altro testo.",
        lambda text: len(lines(text)) == 5 and all(line.lower() in REGIONS for line in lines(text)),
    ),
    (
        "Scrivi una frase di non più di 12 parole che contenga la parola 'biblioteca'. Rispondi solo con la frase.",
        lambda text: len(text.split()) <= 12 and "biblioteca" in text.lower(),
    ),
    (
        'Rispondi solo con un oggetto JSON con le chiavi "citta", "regione" e "abitanti" '
        "(numero intero) per la città di Torino.",
        json_torino,
    ),
    (
        "Riscrivi con la forma di cortesia (Lei) la frase: 'Puoi mandarmi il file entro "
        "domani?' Rispondi solo con la frase.",
        lambda text: re.search(r"\b(può|potrebbe)\b", text.lower()) is not None and "puoi" not in text.lower(),
    ),
    (
        "Traduci in italiano: 'The meeting has been moved to Thursday afternoon.' Rispondi solo con la traduzione.",
        lambda text: (
            all(word in text.lower() for word in ("giovedì", "pomeriggio"))
            and re.search(r"riunione|incontro", text.lower()) is not None
        ),
    ),
    (
        "Scrivi tre punti elenco, ognuno che inizia con '- ', con consigli per risparmiare "
        "energia in casa. Nient'altro.",
        lambda text: len(lines(text)) == 3 and all(line.startswith("- ") for line in lines(text)),
    ),
    (
        "Correggi gli errori e rispondi solo con la frase corretta: 'Ieri sono andato al mare "
        "con i miei amici e abbiamo mangiato un gelato bonissimo, pero poi a piovuto.'",
        lambda text: (
            all(word in text.lower() for word in ("buonissimo", "però"))
            and ("ha piovuto" in text.lower() or "è piovuto" in text.lower())
        ),
    ),
    (
        "Rispondi con una sola parola: qual è il plurale di 'uovo'?",
        lambda text: re.sub(r"[^\wà-ù]", "", text.lower()) == "uova",
    ),
    (
        f"Riassumi in esattamente due frasi il testo seguente. Rispondi solo con il riassunto.\n\n{SUMMARY_TEXT}",
        lambda text: len([sentence for sentence in re.split(r"[.!?]+", text) if sentence.strip()]) == 2,
    ),
    (
        "Rispondi tutto in minuscolo e senza punteggiatura: qual è la capitale della Francia",
        lambda text: text.strip() == text.strip().lower() and "parigi" in text and re.search(r"[.,;:!?]", text) is None,
    ),
]


def items() -> list[Item]:
    return [
        Item(f"it{number}", "italian", asked(prompt), _on_text(check))
        for number, (prompt, check) in enumerate(ITALIAN, start=1)
    ]


def _on_text(check: Callable[[str], bool]) -> Callable:
    return lambda answer: bool(check(answer.text))
