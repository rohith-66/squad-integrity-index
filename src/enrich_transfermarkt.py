"""
Phase 2 — Squad Integrity Index (SII) Project
============================================================
Transfermarkt enrichment scraper.

Search result table.items[0] odd row contains everything needed:
  tds[2]  = player name
  tds[4]  = position code (CB, CF, GK, etc.)
  tds[8]  = market value (€50.00m)
  hrefs[1] = /slug/profil/spieler/ID

So we extract all data from search results — no profile page fetch needed.
One request per player instead of two. Twice as fast, half the rate-limit risk.

Usage:
    python src/enrich_transfermarkt.py       ← full run
    python src/rerun_misses.py               ← retry nulls only

Output:
    data/wc2026_squads_enriched.csv
    data/tm_cache.json
"""

import re
import json
import time
import random
import logging
import unicodedata
import requests
from bs4 import BeautifulSoup
from pathlib import Path
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_CSV   = Path(__file__).resolve().parents[1] / "data" / "wc2026_squads_raw.csv"
OUTPUT_CSV  = Path(__file__).resolve().parents[1] / "data" / "wc2026_squads_enriched.csv"
CACHE_FILE  = Path(__file__).resolve().parents[1] / "data" / "tm_cache.json"

BASE_URL    = "https://www.transfermarkt.com"
SEARCH_URL  = f"{BASE_URL}/schnellsuche/ergebnis/schnellsuche"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Referer": "https://www.transfermarkt.com/",
}

DELAY_MIN  = 1.0
DELAY_MAX  = 2.0
RETRY_WAIT = 8.0

# Transfermarkt position codes → our standard codes
# Search result tds[4] already gives short codes (CB, CF, GK, LW etc.)
# but some come as full words — map both forms
TM_POSITION_MAP = {
    # Short codes (already correct)
    "GK":  "GK",
    "CB":  "CB",
    "LB":  "LB",
    "RB":  "RB",
    "LWB": "LWB",
    "RWB": "RWB",
    "SW":  "SW",
    "DM":  "DM",
    "CM":  "CM",
    "AM":  "AM",
    "LM":  "LM",
    "RM":  "RM",
    "CF":  "CF",
    "SS":  "SS",
    "LW":  "LW",
    "RW":  "RW",
    # Full names (from profile page fallback)
    "goalkeeper":         "GK",
    "centre-back":        "CB",
    "left-back":          "LB",
    "right-back":         "RB",
    "left wing-back":     "LWB",
    "right wing-back":    "RWB",
    "sweeper":            "SW",
    "defensive midfield": "DM",
    "central midfield":   "CM",
    "attacking midfield": "AM",
    "left midfield":      "LM",
    "right midfield":     "RM",
    "centre-forward":     "CF",
    "second striker":     "SS",
    "left winger":        "LW",
    "right winger":       "RW",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("sii.tm")


# ── Cache ─────────────────────────────────────────────────────────────────────

def load_cache(path: Path) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


# ── HTTP ──────────────────────────────────────────────────────────────────────

def get(session, url, params=None, retries=3):
    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, headers=HEADERS, timeout=20)
            if resp.status_code == 200:
                return resp
            elif resp.status_code in (429, 503, 502):
                wait = RETRY_WAIT * (attempt + 1)
                log.warning("HTTP %d — waiting %.0fs", resp.status_code, wait)
                time.sleep(wait)
            else:
                log.warning("HTTP %d for %s", resp.status_code, url)
                return None
        except requests.RequestException as e:
            log.warning("Request error (attempt %d): %s", attempt + 1, e)
            time.sleep(RETRY_WAIT)
    return None


def polite_sleep():
    time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))


# ── Helpers ───────────────────────────────────────────────────────────────────

def sanitize_name(name: str) -> str:
    """Strip diacritics, replace hyphens with spaces, remove special chars."""
    nfkd = unicodedata.normalize("NFKD", name)
    out  = "".join(c for c in nfkd if not unicodedata.combining(c))
    out  = re.sub(r"[-_]", " ", out)
    out  = re.sub(r"[^\w\s]", "", out)
    return " ".join(out.split())


def parse_market_value(raw: str) -> int | None:
    """'€50.00m' → 50_000_000  |  '€850Th.' → 850_000  |  '-' → None"""
    raw = raw.strip()
    if not raw or raw in ("-", "—", ""):
        return None
    m = re.search(r"([\d.,]+)\s*(m|Th\.|bn|k)?", raw.replace(",", "."), re.I)
    if not m:
        return None
    val  = float(m.group(1))
    unit = (m.group(2) or "").lower()
    if "bn" in unit:    val *= 1_000_000_000
    elif "m" in unit:   val *= 1_000_000
    elif "th" in unit or "k" in unit: val *= 1_000
    return int(val)


def map_position(raw: str) -> str | None:
    """Map TM position string → standard code."""
    if not raw:
        return None
    # Try direct short-code match first (CB, GK, LW …)
    upper = raw.strip().upper()
    if upper in TM_POSITION_MAP:
        return TM_POSITION_MAP[upper]
    # Try full-name match (from profile page)
    lower = raw.strip().lower()
    # Handle "Attack - Centre-Forward" format
    specific = lower.split(" - ")[-1].strip()
    return TM_POSITION_MAP.get(specific)


# ── Core search — extracts everything from the search result row ──────────────

def _find_players_table(soup):
    """Find the players table specifically — page has multiple table.items."""
    for table in soup.find_all("table", class_="items"):
        if table.find("a", href=re.compile(r"/profil/spieler/\d+")):
            return table
    return None


def _do_search(session, query: str) -> list[dict]:
    """Execute one TM search and return list of candidate dicts."""
    resp = get(session, SEARCH_URL, params={"query": query})
    if not resp or "keinergebnis" in resp.url:
        return []

    soup = BeautifulSoup(resp.text, "lxml")
    players_table = _find_players_table(soup)
    if not players_table:
        return []

    candidates = []
    for row in players_table.find_all("tr", class_=["odd", "even"]):
        tds   = row.find_all("td")
        links = [a["href"] for a in row.find_all("a", href=re.compile(r"/profil/spieler/\d+"))]
        if not links or len(tds) < 9:
            continue
        candidates.append({
            "name": tds[2].get_text(strip=True) if len(tds) > 2 else "",
            "url":  BASE_URL + links[0],
            "club": tds[3].get_text(strip=True) if len(tds) > 3 else "",
            "pos":  tds[4].get_text(strip=True) if len(tds) > 4 else "",
            "mv":   tds[8].get_text(strip=True) if len(tds) > 8 else "",
        })
    return candidates


def reverse_name(name: str) -> str:
    """'Kim Seung gyu' → 'Seung gyu Kim'  (move first word to end)."""
    words = name.split()
    if len(words) < 2:
        return name
    return " ".join(words[1:] + [words[0]])


def search_player(session, name: str, club: str, team: str) -> dict | None:
    """
    Search TM and extract position + market value directly from result row.
    Tries original name first, then reversed (surname-first → given-first)
    to handle East Asian / Arabic naming conventions.
    """
    base_query = sanitize_name(name)

    # Try 1: original name
    candidates = _do_search(session, base_query)

    # Try 2: reversed name order (handles Korean, Japanese, Arabic etc.)
    if not candidates:
        polite_sleep()
        rev_query  = reverse_name(base_query)
        if rev_query != base_query:
            candidates = _do_search(session, rev_query)

    if not candidates:
        return None

    # Disambiguate: prefer club name match
    club_lower = club.lower()
    if club_lower:
        for c in candidates:
            if club_lower in c["club"].lower():
                return c

    return candidates[0]


# ── Enrichment loop ───────────────────────────────────────────────────────────

def enrich(df: pd.DataFrame, cache: dict, session: requests.Session) -> pd.DataFrame:
    results = []
    total   = len(df)

    for i, row in df.iterrows():
        cache_key = f"{row['name']}|{row['team']}"

        if cache_key in cache:
            log.info("[%d/%d] CACHED  %s", i + 1, total, row["name"])
            results.append(cache[cache_key])
            continue

        log.info("[%d/%d] %s  (%s)", i + 1, total, row["name"], row["team"])

        entry = {
            "name":             row["name"],
            "team":             row["team"],
            "tm_position":      None,
            "tm_position_code": None,
            "market_value_eur": None,
            "tm_url":           None,
        }

        # Fresh session every player — TM fingerprints long-lived sessions as bots
        fresh = requests.Session()
        fresh.headers.update(HEADERS)
        candidate = search_player(fresh, row["name"], row["club"], row["team"])
        fresh.close()
        polite_sleep()

        if candidate:
            pos_code = map_position(candidate["pos"])
            mv       = parse_market_value(candidate["mv"])
            entry.update({
                "tm_position":      candidate["pos"],
                "tm_position_code": pos_code,
                "market_value_eur": mv,
                "tm_url":           candidate["url"],
            })
            mv_str = f"€{mv:,}" if mv else "—"
            log.info("   ✓ pos=%-4s  mv=%s", pos_code or "?", mv_str)
        else:
            log.warning("   ✗ No result")

        cache[cache_key] = entry
        results.append(entry)

        if (i + 1) % 10 == 0:
            save_cache(cache, CACHE_FILE)

    save_cache(cache, CACHE_FILE)
    return pd.DataFrame(results)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    if not INPUT_CSV.exists():
        log.error("Input not found: %s  — run scrape_squads.py first", INPUT_CSV)
        return

    df    = pd.read_csv(INPUT_CSV)
    cache = load_cache(CACHE_FILE)
    log.info("Loaded %d players  |  Cache: %d entries", len(df), len(cache))

    session = requests.Session()
    session.headers.update(HEADERS)

    enriched = enrich(df, cache, session)

    merged = df.merge(
        enriched[["name", "team", "tm_position", "tm_position_code",
                  "market_value_eur", "tm_url"]],
        on=["name", "team"], how="left",
    )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    n_pos = merged["tm_position_code"].notna().sum()
    n_mv  = merged["market_value_eur"].notna().sum()
    total = len(merged)
    log.info("\n══ Enrichment summary ════════════════════════")
    log.info("Total    : %d", total)
    log.info("Position : %d  (%.1f%%)", n_pos, 100 * n_pos / total)
    log.info("Mkt val  : %d  (%.1f%%)", n_mv,  100 * n_mv  / total)
    log.info("\n── Position breakdown ────────────────────────")
    log.info("\n%s", merged["tm_position_code"].value_counts().to_string())
    log.info("\n✅  Saved → %s", OUTPUT_CSV)


if __name__ == "__main__":
    main()