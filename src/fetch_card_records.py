"""Fetch pre-UFC pro records for the newcomers on a fight card.

    python src\\fetch_card_records.py "Name 1" "Name 2" ...

Only fighters with 2 or fewer UFC fights in our data, or not in our data at all, are
considered, and only those with no file in data/pro_history_raw/ are fetched. A
fighter with a long UFC record doesn't need a pre-UFC record.

Rules (free plan):
- The key comes only from UFCAL_API_KEY and is never printed or saved.
- /v1/usage is called first; if fewer than 50 requests are left, nothing is fetched.
- Requests are at least 7.5 seconds apart, with a hard cap (default 40, counting the
  usage calls).
- Stops at once, with no retry, on 401, 403, 429, 5xx or a network error.
- Every request is logged to reports/pro_records_fetch_log.csv (name, slug, status, time).

Nothing here touches the model, the predictions or the journal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import pro_records as pr  # noqa: E402
from src.fight_card import NameIndex  # noqa: E402

MIN_LEFT = 50


def eligible(names: list[str], fights, fighters) -> tuple[list[str], list[str]]:
    """(names to consider, names left out because they have more than 2 UFC fights)."""
    index = NameIndex(fighters)
    keep, long_record = [], []
    for name in names:
        m = index.match(name)
        if m.status != "matched":          # not in our data (or ambiguous): consider it
            keep.append(name)
            continue
        n = int(((fights["r_id"] == m.fighter_id) | (fights["b_id"] == m.fighter_id)).sum())
        (keep if n <= pr.MAX_UFC_FIGHTS else long_record).append(name)
    return keep, long_record


def main(argv: list[str] | None = None, client: pr.Client | None = None,
         raw_dir: Path = pr.RAW_DIR, data=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", help="fighter names, as on the card")
    ap.add_argument("--cap", type=int, default=pr.DEFAULT_CAP, help="most requests to make (default 40)")
    ap.add_argument("--usage-at-end", action="store_true",
                    help="call /v1/usage again at the end (one more request) to confirm what's left")
    args = ap.parse_args(argv)

    if data is None:
        from src.features import load_processed
        data = load_processed(ROOT / "data" / "processed")
    fights, fighters = data[0], data[1]
    keep, long_record = eligible(args.names, fights, fighters)
    for n in long_record:
        print(f"skip  {n}: more than {pr.MAX_UFC_FIGHTS} UFC fights in our data")
    cached = [n for n in keep if pr.cache_path(n, raw_dir).is_file()]
    for n in cached:
        print(f"have  {n}: already cached, not requested")
    todo = [n for n in keep if n not in cached]
    if not todo:
        print("Nothing to fetch. Requests used: 0.")
        return 0

    client = client or pr.Client(cap=args.cap)
    try:
        use = client.usage()
    except pr.Stop as e:
        print(f"STOP before fetching: {e}. Requests used: {client.used}.")
        return 3
    if not use:
        print(f"STOP: /v1/usage gave no readable answer. Requests used: {client.used}.")
        return 3
    left = use["requests_limit"] - use["requests_used"]
    print(f"usage {use['requests_used']} of {use['requests_limit']} used this month, {left} left")
    if left < MIN_LEFT:
        print(f"STOP: fewer than {MIN_LEFT} requests left. Requests used: {client.used}.")
        return 2

    result = pr.fetch_missing(todo, raw_dir=raw_dir, client=client)
    for n in result["fetched"]:
        print(f"got   {n}")
    for n in result["not_found"]:
        print(f"none  {n}: not found (slug guess and one search)")
    for n in result["skipped"]:
        print(f"left  {n}: not fetched (stopped)")
    if result["stopped"]:
        print(f"STOPPED: {result['stopped']} (no retry)")

    end = None
    if args.usage_at_end and not result["stopped"]:
        try:
            end = client.usage()
        except pr.Stop as e:
            print(f"STOP on the closing usage call: {e}")
    if end:
        print(f"Requests used: {client.used}. /v1/usage now says {end['requests_used']} of "
              f"{end['requests_limit']} used, {end['requests_limit'] - end['requests_used']} left.")
    else:
        est = left - (client.used - 1)
        print(f"Requests used: {client.used}. About {est} left this month "
              f"(from the usage call at the start; not re-checked).")
    return 3 if result["stopped"] else 0


if __name__ == "__main__":
    sys.exit(main())
