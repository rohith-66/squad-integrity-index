"""
Phase 1 — Squad Integrity Index (SII) Project
============================================================
Wikipedia scraper: 2026 FIFA World Cup squads.

Real HTML structure (confirmed via debug):
  Headings: plain <h2>/<h3> with NO mw-headline span — text directly in tag
  Table row layout:
    <th> Player name </th>
    <td> Squad No.  </td>   td[0]
    <td> 1GK / 2DF  </td>   td[1]  (sort-prefix + pos abbreviation)
    <td> (YYYY-MM-DD)... </td>  td[2]  DOB
    <td> Caps  </td>         td[3]
    <td> Goals </td>         td[4]
    <td> Club  </td>         td[5]

Usage:
    python src/scrape_squads.py

Output:
    data/wc2026_squads_raw.csv
"""

import re
import json
import logging
import urllib.request
import urllib.parse
import ssl
import pandas as pd
from pathlib import Path

# ── Config ───────────────────────────────────────────────────────────────────
WIKI_PAGE  = "2026_FIFA_World_Cup_squads"
WIKI_API   = "https://en.wikipedia.org/w/api.php"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT_CSV = OUTPUT_DIR / "wc2026_squads_raw.csv"

USER_AGENT = (
    "SII-Research/1.0 (Squad Integrity Index FIFA analytics; "
    "https://github.com/sii-project) Python-urllib/3.x"
)

POSITION_MAP = {
    "GK": "Goalkeeper",
    "DF": "Defender",
    "MF": "Midfielder",
    "FW": "Forward",
}

# H2 section names that are NOT teams
SKIP_H2 = re.compile(
    r"^(Group\s|Statistics|Notes|References|External|See also)",
    re.I,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("sii.scraper")


# ── Network ───────────────────────────────────────────────────────────────────

def fetch_wiki_html(page: str) -> str:
    params = urllib.parse.urlencode({
        "action": "parse",
        "page":   page,
        "prop":   "text",
        "format": "json",
    })
    url = f"{WIKI_API}?{params}"
    log.info("Requesting: %s", url)
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
        data = json.loads(resp.read())
    html = data["parse"]["text"]["*"]
    log.info("HTML received — %d chars", len(html))
    return html


# ── Helpers ───────────────────────────────────────────────────────────────────

def clean(cell) -> str:
    for tag in cell.find_all("sup"):
        tag.decompose()
    for span in cell.find_all("span", style=lambda s: s and "display:none" in s):
        span.decompose()
    return " ".join(cell.get_text(" ", strip=True).split())


def parse_dob(cell) -> str:
    """
    Extract ISO date from a DOB <td>.
    Wikipedia stores it in a hidden <span> like:
        <span style="display:none">2000-05-17</span>May 17, 2000 (aged 26)
    OR inside a bdi/span with class 'bday':
        <span class="bday">2000-05-17</span>
    We read the cell BEFORE cleaning to capture those hidden values.
    """
    # Try bday span first (most reliable)
    bday = cell.find("span", class_="bday")
    if bday:
        return bday.get_text(strip=True)
    # Try any hidden span containing an ISO date
    for span in cell.find_all("span", style=lambda s: s and "display:none" in s):
        text = span.get_text(strip=True)
        if re.match(r"\d{4}-\d{2}-\d{2}", text):
            return text
    # Fall back: search visible text for parenthesised ISO date
    raw = cell.get_text(" ", strip=True)
    m = re.search(r"\((\d{4}-\d{2}-\d{2})\)", raw)
    return m.group(1) if m else raw.strip()


def parse_pos(raw: str) -> str:
    """'1GK' -> 'Goalkeeper',  '2DF' -> 'Defender', etc."""
    abbr = re.sub(r"^\d+", "", raw.strip()).upper()  # strip leading sort digit
    return POSITION_MAP.get(abbr, abbr)


def to_int(raw: str):
    digits = re.sub(r"[^\d]", "", raw)
    return int(digits) if digits else None


# ── Table parser ──────────────────────────────────────────────────────────────

def parse_table(table, team: str) -> list[dict]:
    """
    Each player row:
        <th> name </th>
        <td> No.  </td>  [0]
        <td> pos  </td>  [1]  e.g. "1GK"
        <td> dob  </td>  [2]
        <td> caps </td>  [3]
        <td> goals</td>  [4]
        <td> club </td>  [5]
    """
    players = []
    for row in table.find_all("tr"):
        tds = row.find_all("td")
        ths = row.find_all("th")

        # Player rows: exactly 1 <th> (name) + 6 <td>s
        if len(tds) < 6 or len(ths) < 1:
            continue

        # Skip the header row (its th text is "No." / "Pos." etc.)
        if ths[0].get_text(strip=True) in ("No.", "Pos.", "Player", "#"):
            continue

        name = re.sub(r"\s*\(?\s*c(?:aptain)?\s*\)?\s*$", "", clean(ths[0]), flags=re.I).strip()
        if not name:
            continue

        players.append({
            "team":     team,
            "position": parse_pos(clean(tds[1])),
            "name":     name,
            "dob":      parse_dob(tds[2]),  # pass raw cell, not cleaned text
            "caps":     to_int(clean(tds[3])),
            "goals":    to_int(clean(tds[4])),
            "club":     clean(tds[5]),
        })

    return players


# ── Main scraper ──────────────────────────────────────────────────────────────

def scrape(page: str) -> pd.DataFrame:
    from bs4 import BeautifulSoup

    html = fetch_wiki_html(page)
    soup = BeautifulSoup(html, "lxml")
    content = soup.find("div", {"class": "mw-parser-output"}) or soup

    all_players: list[dict] = []
    current_team: str | None = None
    teams_seen: set[str] = set()

    for el in content.find_all(["h2", "h3", "table"]):
        if el.name == "h2":
            text = el.get_text(strip=True)
            if SKIP_H2.match(text):
                current_team = None  # stop parsing after stats/refs sections
            # h2s are group headers, not teams — don't set current_team

        elif el.name == "h3":
            text = el.get_text(strip=True)
            current_team = text
            log.info("→ Team: %s", current_team)

        elif el.name == "table" and current_team:
            if "wikitable" not in el.get("class", []):
                continue
            players = parse_table(el, current_team)
            if players:
                all_players.extend(players)
                if current_team not in teams_seen:
                    teams_seen.add(current_team)
                    log.info("   ✓ %d players", len(players))

    log.info("\n══ Scrape summary ════════════════════════════")
    log.info("Teams   : %d", len(teams_seen))
    log.info("Players : %d", len(all_players))

    return pd.DataFrame(
        all_players,
        columns=["team", "position", "name", "dob", "caps", "goals", "club"]
    )


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = scrape(WIKI_PAGE)

    if df.empty:
        log.error("DataFrame is empty — verify page structure or network access.")
        return

    log.info("\n── Preview (first 10 rows) ───────────────────")
    log.info("\n%s", df.head(10).to_string(index=False))
    log.info("\n── Null counts ───────────────────────────────")
    log.info("\n%s", df.isnull().sum().to_string())
    log.info("\n── Players per team ──────────────────────────")
    log.info("\n%s", df["team"].value_counts().sort_index().to_string())

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    log.info("\n✅  Saved → %s  [%d rows × %d cols]", OUTPUT_CSV, *df.shape)


if __name__ == "__main__":
    main()