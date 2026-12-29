#!/usr/bin/env python3
"""Time a server's greedy decode (LLMBar's splash-m1, or ours, on loopback) on the oracle prompts.

Sends the 20 prompts of ``dump_teacher_logits.py`` as ids, each with a fresh ``cache_salt``,
and streams 257 tokens of each, past an end of text unless ``--eos`` is given (our server
refuses ``ignore_eos``): the speed is the tokens after the first over the time from the first
text to the last. A short request goes first: it starts LLMBar's model. The
``m6_speculate`` test times ours without a server on the same prompts. The LLMBar API key is
read from its settings at run time and never printed or stored. Needs only the standard library.

``--long`` times the prompts of ``dump_long.py`` and ``dump_use.py`` instead. With ``--family
glimmer`` it starts splash-m1 1.9.1-m1.1 on Muse Glimmer itself (``family.py``) and stops it, with
``--family nemochonk`` iansltx's engine on NemoChonk.

Usage: python3 -I scripts/oracle/time_decode.py [--family m6|glimmer|nemochonk] [--port PORT]
       [--model NAME] [--eos] [--long]
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import family as families

TOKENS = 257
TIMEOUT_S = 600


def _speed(args: argparse.Namespace, key: str, tokens: list[int], count: int) -> float:
    """Tokens a second after the first one."""
    body = {
        "model": args.model,
        "prompt": tokens,
        "max_tokens": count,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_salt": secrets.token_hex(16),
    }
    if not args.eos:
        body["ignore_eos"] = True
    request = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    times = []
    written = 0
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            for line in response:
                if not line.startswith(b"data: {"):
                    continue
                event = json.loads(line.removeprefix(b"data: "))
                if event.get("choices") and event["choices"][0].get("text"):
                    times.append(time.monotonic())
                if event.get("usage"):
                    written = event["usage"]["completion_tokens"]
    except urllib.error.HTTPError as error:
        text = error.read().decode(errors="replace")[:500]
        raise SystemExit(f"error: HTTP {error.code}: {text}")
    if len(times) < 2 or (written != count and not args.eos):
        raise SystemExit(f"error: {written} tokens in {len(times)} parts, {count} asked")
    return (written - 1) / (times[-1] - times[0])


def _short(directory: Path) -> list[tuple[str, list[int]]]:
    folder = directory / "decode" / "teacher"
    files = sorted(file for file in folder.glob("*.json") if file.name != "summary.json")
    prompts = [(file.stem, json.loads(file.read_text())) for file in files]
    return [(name, prompt["ids"][: prompt["prompt_len"]]) for name, prompt in prompts]


def _long(directory: Path) -> list[tuple[str, list[int]]]:
    files = [directory / part / "streams.json" for part in ("long", "use")]
    streams = [json.loads(file.read_text())["streams"] for file in files if file.exists()]
    return [(one["name"], one["prompt_tokens"]) for some in streams for one in some]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    families.add_arguments(parser, dumps=False)
    parser.add_argument("--eos", action="store_true", help="stop at an end of text")
    parser.add_argument("--long", action="store_true", help="the long prompts")
    args = parser.parse_args()
    family = families.resolve(args)
    prompts = _long(family.directory) if args.long else _short(family.directory)
    if not prompts:
        parser.error("no prompts, run dump_teacher_logits.py, dump_long.py or dump_use.py first")
    speeds = []
    with families.serve(family, args) as key:
        _speed(args, key, prompts[0][1], 16)
        for name, ids in prompts:
            speeds.append(_speed(args, key, ids, TOKENS))
            print(f"{name} ({len(ids)}): {speeds[-1]:.1f} tok/s", flush=True)
    print(f"mean of {len(speeds)}: {sum(speeds) / len(speeds):.1f} tok/s")


if __name__ == "__main__":
    main()
