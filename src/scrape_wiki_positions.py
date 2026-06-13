"""
Phase 4a (revised) — Wikipedia Position History Scraper
Squad Integrity Index · FIFA World Cup 2026

Uses the Wikipedia REST API (no scraping, explicitly allowed) to extract
every position each player is described as playing, from their article extract.

Strategy:
  1. Search Wikipedia for "{name} footballer" using the search API
  2. Pull the page extract (first paragraph)
  3. Parse position mentions using a regex + position vocabulary
  4. Fall back to Phase 2 tm_position_code if Wikipedia has nothing useful

Output: data/tm_positions.csv  (same schema as before — drop-in replacement)
Columns: name, team, tm_url, pos_label, pos_code, is_primary, side

Usage:
    python src/scrape_wiki_positions.py
    python src/scrape_wiki_positions.py --limit 20   # test run
    python src/scrape_wiki_positions.py --resume     # skip cached
"""

import json
import re
import time
import random
import logging
import argparse
from pathlib import Path

import requests
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parents[1]
INPUT_CSV  = ROOT / "data" / "wc2026_squads_enriched.csv"
OUTPUT_CSV = ROOT / "data" / "tm_positions.csv"
CACHE_FILE = ROOT / "data" / "wiki_pos_cache.json"

# ── Wikipedia API ─────────────────────────────────────────────────────────────
WIKI_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"
WIKI_SEARCH  = "https://en.wikipedia.org/w/api.php"
HEADERS      = {"User-Agent": "SII-Project/1.0 (academic research; contact: sii@example.com)"}
DELAY        = 0.5   # Wikipedia asks for max 200 req/s; we stay well under

# ── Position vocabulary ───────────────────────────────────────────────────────
# Maps any phrase found in a Wikipedia extract → our position code
# Ordered longest-match first to avoid "back" matching before "right-back"
POSITION_PHRASES = [
    # Goalkeepers
    (r"\bgoalkeeper\b",                          "GK",  True,  ""),
    # Defenders
    (r"\bcentr[ae][-\s]back\b",                  "CB",  False, "Centre"),
    (r"\bright[-\s]back\b",                       "RB",  False, "Right"),
    (r"\bleft[-\s]back\b",                        "LB",  False, "Left"),
    (r"\bright\s+wing[-\s]back\b",               "RWB", False, "Right"),
    (r"\bleft\s+wing[-\s]back\b",                "LWB", False, "Left"),
    (r"\bwing[-\s]back\b",                        "LWB", False, ""),   # generic
    (r"\bsweeper\b",                              "CB",  False, "Centre"),
    (r"\bball[-\s]playing\s+defender\b",          "CB",  False, "Centre"),
    # Midfielders
    (r"\bdefensive\s+mid(?:field(?:er)?)?\b",     "DM",  False, ""),
    (r"\bholding\s+mid(?:field(?:er)?)?\b",       "DM",  False, ""),
    (r"\bdeep[-\s]lying\s+mid(?:field(?:er)?)?\b","DM",  False, ""),
    (r"\bcentral\s+mid(?:field(?:er)?)?\b",       "CM",  False, "Centre"),
    (r"\battacking\s+mid(?:field(?:er)?)?\b",     "AM",  False, ""),
    (r"\bno\.?\s*10\b",                           "AM",  False, ""),
    (r"\bplaymaker\b",                            "CM",  False, ""),
    (r"\bleft\s+mid(?:field(?:er)?)?\b",          "LM",  False, "Left"),
    (r"\bright\s+mid(?:field(?:er)?)?\b",         "RM",  False, "Right"),
    (r"\bmid(?:field(?:er)?)?\b",                 "CM",  False, ""),   # generic
    # Forwards / Attackers
    (r"\bright\s+wing(?:er)?\b",                  "RW",  False, "Right"),
    (r"\bleft\s+wing(?:er)?\b",                   "LW",  False, "Left"),
    (r"\bwing(?:er)?\b",                          "LW",  False, ""),   # generic
    (r"\bcentre[-\s]forward\b",                   "CF",  False, "Centre"),
    (r"\bcenter[-\s]forward\b",                   "CF",  False, "Centre"),
    (r"\bfalse\s+nine\b",                         "CF",  False, "Centre"),
    (r"\bstrik(?:er|ing\s+forward)\b",            "CF",  False, ""),
    (r"\bsecond\s+strik(?:er)?\b",               "SS",  False, ""),
    (r"\bforw(?:ard)?\b",                         "CF",  False, ""),   # generic
]

# Compile once
COMPILED = [(re.compile(pat, re.IGNORECASE), code, broad, side)
            for pat, code, broad, side in POSITION_PHRASES]

# ── Full label map (code → display label) ────────────────────────────────────
CODE_TO_LABEL = {
    "GK": "Goalkeeper",      "CB": "Centre-Back",
    "LB": "Left-Back",       "RB": "Right-Back",
    "LWB": "Left Wing-Back", "RWB": "Right Wing-Back",
    "DM": "Defensive Midfield", "CM": "Central Midfield",
    "AM": "Attacking Midfield", "LM": "Left Midfield",
    "RM": "Right Midfield",  "LW": "Left Winger",
    "RW": "Right Winger",    "SS": "Second Striker",
    "CF": "Centre-Forward",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Wikipedia fetch ───────────────────────────────────────────────────────────
def wiki_title_from_name(name: str, team: str) -> str | None:
    """
    Search Wikipedia for a footballer by name.
    Returns the best-matching page title or None.
    """
    # Try direct title first (fastest)
    candidates = [
        name,
        f"{name} (footballer)",
        f"{name} (soccer)",
    ]
    session = requests.Session()

    for title in candidates:
        slug = title.replace(" ", "_")
        r = session.get(
            WIKI_SUMMARY.format(title=slug),
            headers=HEADERS, timeout=10
        )
        if r.status_code == 200:
            data = r.json()
            extract = data.get("extract", "").lower()
            # Confirm it's a footballer article
            if any(kw in extract for kw in
                   ["footballer", "football", "soccer", "midfielder",
                    "striker", "goalkeeper", "defender", "winger"]):
                return data.get("title", title)
        time.sleep(0.2)

    # Fall back to search API
    params = {
        "action":   "query",
        "list":     "search",
        "srsearch": f"{name} footballer",
        "srlimit":  3,
        "format":   "json",
    }
    r = session.get(WIKI_SEARCH, params=params, headers=HEADERS, timeout=10)
    if r.status_code == 200:
        results = r.json().get("query", {}).get("search", [])
        if results:
            return results[0]["title"]

    return None


def fetch_extract(title: str) -> str | None:
    """Fetch the plain-text extract (first paragraph) for a Wikipedia title."""
    slug = title.replace(" ", "_")
    r = requests.get(
        WIKI_SUMMARY.format(title=slug),
        headers=HEADERS, timeout=10
    )
    if r.status_code == 200:
        return r.json().get("extract", "")
    return None


# ── Position parsing ──────────────────────────────────────────────────────────
def parse_positions_from_extract(extract: str,
                                 fallback_code: str) -> list[dict]:
    """
    Extract all position mentions from a Wikipedia article extract.
    Uses match position in text (earliest mention = primary), so
    'plays as a defensive midfielder or right-back' correctly identifies
    DM as primary even though RB pattern compiles first.
    """
    matches = []
    seen_codes = set()

    for pattern, code, is_broad, side in COMPILED:
        m = pattern.search(extract)
        if m and code not in seen_codes:
            seen_codes.add(code)
            matches.append((m.start(), code, side))

    # Sort by char position — earliest mention = primary role
    matches.sort(key=lambda x: x[0])

    found_positions = []
    for idx, (_, code, side) in enumerate(matches):
        found_positions.append({
            "pos_label":  CODE_TO_LABEL.get(code, code),
            "pos_code":   code,
            "is_primary": idx == 0,
            "side":       side,
        })

    if not found_positions:
        found_positions = [{
            "pos_label":  CODE_TO_LABEL.get(fallback_code, fallback_code),
            "pos_code":   fallback_code,
            "is_primary": True,
            "side":       "",
        }]

    return found_positions



# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit",  type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--input",  default=str(INPUT_CSV))
    ap.add_argument("--output", default=str(OUTPUT_CSV))
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    log.info(f"Loaded {len(df)} players from {args.input}")

    if args.limit:
        df = df.head(args.limit)
        log.info(f"Limiting to {args.limit} players")

    # Load cache
    cache_path = Path(CACHE_FILE)
    cache: dict = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())
        log.info(f"Cache: {len(cache)} players already done")

    results = []
    total = len(df)

    for i, row in enumerate(df.itertuples(), 1):
        name     = str(row.name)
        team     = str(row.team)
        tm_url   = str(getattr(row, "tm_url", ""))
        fallback = str(getattr(row, "tm_position_code", "CM"))

        cache_key = name.lower().strip()

        if args.resume and cache_key in cache:
            log.info(f"[{i:4d}/{total}] CACHED  {name}")
            for pos in cache[cache_key]:
                results.append({"name": name, "team": team,
                                 "tm_url": tm_url, **pos})
            continue

        log.info(f"[{i:4d}/{total}] {name}  ({team})")

        # Step 1: find Wikipedia title
        title = wiki_title_from_name(name, team)
        if not title:
            log.warning(f"  No Wikipedia page found — using Phase 2 fallback")
            positions = [{
                "pos_label":  CODE_TO_LABEL.get(fallback, fallback),
                "pos_code":   fallback,
                "is_primary": True,
                "side":       "",
            }]
        else:
            # Step 2: fetch extract
            extract = fetch_extract(title)
            if not extract:
                log.warning(f"  No extract for '{title}' — using Phase 2 fallback")
                positions = [{
                    "pos_label":  CODE_TO_LABEL.get(fallback, fallback),
                    "pos_code":   fallback,
                    "is_primary": True,
                    "side":       "",
                }]
            else:
                # Step 3: parse positions
                positions = parse_positions_from_extract(extract, fallback)
                codes = [p["pos_code"] for p in positions]
                log.info(f"  '{title}' -> {codes}")

        # Save to cache
        cache[cache_key] = positions
        cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False))

        for pos in positions:
            results.append({"name": name, "team": team, "tm_url": tm_url, **pos})

        time.sleep(random.uniform(DELAY, DELAY * 2))

    # Write output
    out_df = pd.DataFrame(results, columns=[
        "name", "team", "tm_url", "pos_label", "pos_code", "is_primary", "side"
    ])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)

    # Summary
    multi = out_df.groupby("name").filter(lambda x: len(x) > 1)["name"].nunique()
    log.info(f"\n{'='*60}")
    log.info(f"  Done. {len(out_df)} position rows, {out_df['name'].nunique()} players")
    log.info(f"  Players with multiple positions: {multi}")
    log.info(f"  Position distribution:\n{out_df['pos_code'].value_counts().to_string()}")
    log.info(f"  Output -> {args.output}")
    log.info(f"{'='*60}")


if __name__ == "__main__":
    main()