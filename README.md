# Squad Integrity Index — FIFA World Cup 2026

Position-by-position squad depth analysis for all 48 WC 2026 teams.

## What it does
Scores each team's backup quality gap position by position — not who's in the squad, but what happens when key players are unavailable.

## Pipeline
| Phase | Script | Output |
|-------|--------|--------|
| 1 | `src/scrape_squads.py` | `data/wc2026_squads.csv` |
| 2 | `src/enrich_transfermarkt.py` | `data/wc2026_squads_enriched.csv` |
| 3 | `src/scrape_wiki_positions.py` | `data/tm_positions.csv` |
| 4 | `src/fetch_statsbomb.py` | `data/statsbomb_effectiveness.csv` |
| 5 | `src/score_sii_v2.py` | `data/sii_scores_v2.csv` |
| 6 | `src/matchday_card.py` | PNG cards |

## Usage
```bash
python src/matchday_card.py "France" "Senegal"
```

## Data sources
- Transfermarkt — market values and position codes
- Wikipedia REST API — position history per player
- StatsBomb open data — WC 2018/2022 effectiveness metrics

## Stack
Python, BeautifulSoup, Pandas, Pillow
