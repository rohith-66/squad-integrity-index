"""
Phase 4c — SII Scoring Engine v2
Squad Integrity Index · FIFA World Cup 2026

Replaces score_sii.py with a player-history based backup lookup.

Key difference from v1:
    v1 — backup = highest-value player registered at the SAME position code
    v2 — backup = best player in the squad who has HISTORY at that position,
         scored by quality × effectiveness_at_that_position

Three-tier effectiveness lookup:
    Tier 1  StatsBomb open data (WC 2018/2022 event data)
            → actual performance metrics per position per player
    Tier 2  TM position history (minutes proxy)
            → is_primary=True  → 0.90 effectiveness
            → is_primary=False → 0.70 effectiveness (secondary position)
    Tier 3  Universal flexibility matrix (hard-coded domain knowledge)
            → e.g. CM can cover DM at 0.65, LB can cover LWB at 0.85

Backup quality score:
    backup_quality = market_value × effectiveness_at_position

Depth gap:
    gap = starter_quality - backup_quality
    gap_pct = gap / starter_quality   (0 = perfect cover, 1 = no cover at all)

Inputs:
    data/wc2026_squads_enriched.csv   — players + market values
    data/tm_positions.csv             — position history per player (Phase 4a)
    data/statsbomb_effectiveness.csv  — effectiveness scores (Phase 4b)

Outputs:
    data/sii_scores_v2.csv            — one row per team
    data/sii_detail_v2.csv            — one row per team × position

Usage:
    python src/score_sii_v2.py
    python src/score_sii_v2.py --verbose
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parents[1]
ENRICHED_CSV  = ROOT / "data" / "wc2026_squads_enriched.csv"
TM_POS_CSV    = ROOT / "data" / "tm_positions.csv"
SB_EFF_CSV    = ROOT / "data" / "statsbomb_effectiveness.csv"
OUTPUT_SCORES = ROOT / "data" / "sii_scores_v2.csv"
OUTPUT_DETAIL = ROOT / "data" / "sii_detail_v2.csv"

# ── Position weights (same as v1) ─────────────────────────────────────────────
POSITION_WEIGHTS = {
    "GK":  1.0,
    "CB":  0.90, "LB":  0.80, "RB":  0.80, "LWB": 0.70, "RWB": 0.70,
    "DM":  0.90, "CM":  0.80, "AM":  0.70, "LM":  0.60, "RM":  0.60,
    "CF":  0.90, "SS":  0.70, "LW":  0.70, "RW":  0.70,
}

# ── Tier 3: Universal flexibility matrix ──────────────────────────────────────
# Tightened values — cross-position cover should meaningfully hurt depth score.
# A CM covering DM at 0.55 means the backup provides only 55% of the value
# a natural DM would provide — that's a real vulnerability.
FLEXIBILITY = {
    "GK":  {},
    "CB":  {"LB": 0.45, "RB": 0.45, "DM": 0.40},
    "LB":  {"CB": 0.50, "LWB": 0.75, "LM": 0.45, "CM": 0.35},
    "RB":  {"CB": 0.50, "RWB": 0.75, "RM": 0.45, "CM": 0.35},
    "LWB": {"LB": 0.75, "LW": 0.50, "LM": 0.55},
    "RWB": {"RB": 0.75, "RW": 0.50, "RM": 0.55},
    "DM":  {"CM": 0.60, "CB": 0.35},
    "CM":  {"DM": 0.55, "AM": 0.55, "LM": 0.60, "RM": 0.60},
    "AM":  {"CM": 0.55, "SS": 0.55, "LW": 0.45, "RW": 0.45, "CF": 0.40},
    "LM":  {"CM": 0.60, "LW": 0.65, "LB": 0.40, "AM": 0.50},
    "RM":  {"CM": 0.60, "RW": 0.65, "RB": 0.40, "AM": 0.50},
    "LW":  {"LM": 0.65, "AM": 0.55, "SS": 0.45, "CF": 0.40},
    "RW":  {"RM": 0.65, "AM": 0.55, "SS": 0.45, "CF": 0.40},
    "SS":  {"CF": 0.70, "AM": 0.55, "LW": 0.40, "RW": 0.40},
    "CF":  {"SS": 0.70, "LW": 0.35, "RW": 0.35},
}

# ── Tier 2 defaults ───────────────────────────────────────────────────────────
TIER2_PRIMARY   = 0.90
TIER2_SECONDARY = 0.70

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Data loading & preparation ────────────────────────────────────────────────
def load_data(enriched_path=None, tm_pos_path=None, sb_eff_path=None,
              verbose: bool = False):
    enriched_path = enriched_path or ENRICHED_CSV
    tm_pos_path   = tm_pos_path   or TM_POS_CSV
    sb_eff_path   = sb_eff_path   or SB_EFF_CSV

    # Enriched squad data
    squads = pd.read_csv(enriched_path, low_memory=False)
    squads["market_value_eur"] = pd.to_numeric(squads["market_value_eur"], errors="coerce")
    squads["tm_position_code"] = squads["tm_position_code"].str.upper().str.strip()
    # Apply manual position corrections
    corrections_path = ROOT / "data" / "position_corrections.csv"
    if corrections_path.exists():
        corrections = pd.read_csv(corrections_path)
        for _, corr in corrections.iterrows():
            mask = (squads["name"] == corr["name"]) & (squads["team"] == corr["team"])
            if mask.any():
                old = squads.loc[mask, "tm_position_code"].values[0]
                squads.loc[mask, "tm_position_code"] = corr["correct_pos_code"]
                log.info(f"  Correction: {corr['name']} ({corr['team']}) "
                     f"{old} -> {corr['correct_pos_code']}")
    # Fix known bad codes
    squads["tm_position_code"] = squads["tm_position_code"].replace({"DEF": "DM", "MID": "CM"})

    # Impute missing market values: median by position code, then broad position
    for pos_col in ["tm_position_code", "position"]:
        medians = squads.groupby(pos_col)["market_value_eur"].transform("median")
        squads["market_value_eur"] = squads["market_value_eur"].fillna(medians)
    # Final fallback: global median
    squads["market_value_eur"] = squads["market_value_eur"].fillna(
        squads["market_value_eur"].median()
    )
    squads["imputed"] = squads["market_value_eur"].isna()

    if verbose:
        log.info(f"  Squads: {len(squads)} players, {squads['team'].nunique()} teams")
        log.info(f"  Market value coverage: {squads['market_value_eur'].notna().mean():.1%}")

    # TM position history
    if tm_pos_path.exists():
        tm_pos = pd.read_csv(tm_pos_path)
        tm_pos["pos_code"] = tm_pos["pos_code"].str.upper().str.strip()
        # Drop bad codes
        tm_pos = tm_pos[tm_pos["pos_code"].isin(POSITION_WEIGHTS.keys())]
        if verbose:
            log.info(f"  TM positions: {len(tm_pos)} rows, "
                     f"{tm_pos['name'].nunique()} players")
    else:
        log.warning(f"  {tm_pos_path} not found — using Phase 2 positions only (Tier 2/3)")
        tm_pos = None

    # StatsBomb effectiveness
    if sb_eff_path.exists():
        sb_eff = pd.read_csv(sb_eff_path)
        sb_eff["pos_code"] = sb_eff["pos_code"].str.upper().str.strip()
        if verbose:
            log.info(f"  StatsBomb: {len(sb_eff)} rows, "
                     f"{sb_eff['player_name'].nunique()} players")
    else:
        log.warning(f"  {sb_eff_path} not found — Tier 1 effectiveness unavailable")
        sb_eff = None

    return squads, tm_pos, sb_eff


# ── Effectiveness lookup ──────────────────────────────────────────────────────
def build_effectiveness_lookup(tm_pos, sb_eff):
    """
    Returns a function: get_effectiveness(player_name, from_pos, to_pos) → float

    Checks Tier 1 → Tier 2 → Tier 3 in order.
    """

    # Tier 1: StatsBomb — keyed by (lower player_name, pos_code)
    sb_lookup: dict[tuple, float] = {}
    if sb_eff is not None:
        for _, row in sb_eff.iterrows():
            key = (row["player_name"].lower().strip(), row["pos_code"])
            sb_lookup[key] = float(row["effectiveness"]) / 100  # normalise to 0-1

    # Tier 2: TM position history — keyed by (lower name, pos_code)
    tm_lookup: dict[tuple, float] = {}
    if tm_pos is not None:
        for _, row in tm_pos.iterrows():
            key = (str(row["name"]).lower().strip(), str(row["pos_code"]))
            eff = TIER2_PRIMARY if row["is_primary"] else TIER2_SECONDARY
            # Keep the higher effectiveness if player appears multiple times
            tm_lookup[key] = max(tm_lookup.get(key, 0), eff)

    def get_effectiveness(player_name: str, player_primary_pos: str,
                          target_pos: str) -> tuple[float, int]:
        """
        Returns (effectiveness 0-1, tier used 1/2/3).
        Same position always returns (1.0, 0) — no degradation for primary role.
        """
        name_key = player_name.lower().strip()

        # Same position — no degradation
        if player_primary_pos == target_pos:
            return 1.0, 0

        # Tier 1 — StatsBomb
        t1_key = (name_key, target_pos)
        if t1_key in sb_lookup:
            return sb_lookup[t1_key], 1

        # Tier 2 — TM position history
        t2_key = (name_key, target_pos)
        if t2_key in tm_lookup:
            return tm_lookup[t2_key], 2

        # Tier 3 — universal flexibility matrix
        flex = FLEXIBILITY.get(player_primary_pos, {})
        if target_pos in flex:
            return flex[target_pos], 3

        # No viable cover at this position
        return 0.0, 3

    return get_effectiveness


# ── Core scoring ──────────────────────────────────────────────────────────────
def find_best_backup(squad_df: pd.DataFrame, starter_name: str,
                     starter_value: float,
                     target_pos: str, get_effectiveness) -> dict:
    """
    Scan the whole squad for the best backup at target_pos.
    Ranks candidates by effective_cover = min(backup_val, starter_val)/starter_val × eff
    so that a cheap starter with an expensive backup doesn't inflate depth scores.
    """
    candidates = []
    for _, player in squad_df.iterrows():
        if player["name"] == starter_name:
            continue
        primary_pos = str(player["tm_position_code"])
        eff, tier = get_effectiveness(player["name"], primary_pos, target_pos)
        if eff <= 0:
            continue
        bk_val  = float(player["market_value_eur"])
        capped  = min(bk_val, starter_value)
        cover   = (capped / starter_value * eff) if starter_value > 0 else 0.0
        candidates.append({
            "backup_name":    player["name"],
            "backup_primary": primary_pos,
            "backup_value":   bk_val,
            "effectiveness":  round(eff, 3),
            "tier":           tier,
            "backup_quality": cover,   # effective cover ratio (0-1)
        })

    if not candidates:
        return {
            "backup_name": None, "backup_primary": None,
            "backup_value": 0.0, "effectiveness": 0.0,
            "tier": None, "backup_quality": 0.0,
        }

    return max(candidates, key=lambda x: x["backup_quality"])


def score_team(team: str, squad_df: pd.DataFrame,
               get_effectiveness, verbose: bool = False) -> tuple[pd.DataFrame, dict]:
    """
    Score all positions for one team.
    Returns (detail_df, scores_dict).
    """
    detail_rows = []
    pos_gaps = {}

    # Get all positions this team has starters at
    positions = squad_df["tm_position_code"].dropna().unique()

    for pos in positions:
        if pos not in POSITION_WEIGHTS:
            continue
        weight = POSITION_WEIGHTS[pos]

        # Starter = highest market value at this primary position
        pos_players = squad_df[squad_df["tm_position_code"] == pos].sort_values(
            "market_value_eur", ascending=False
        )
        if pos_players.empty:
            continue

        starter = pos_players.iloc[0]
        starter_value = float(starter["market_value_eur"])

        # Find best backup from entire squad
        backup = find_best_backup(squad_df, starter["name"], starter_value,
                                  pos, get_effectiveness)

        # Gap formula (corrected):
        #
        # A backup should never score BETTER than the starter for depth purposes.
        # We cap the backup's contributing value at the starter's value, THEN
        # apply the effectiveness discount for playing out of position.
        #
        # effective_cover = min(backup_value, starter_value) / starter_value
        #                   × effectiveness_at_this_position
        #
        # This means:
        #   - A €8M player covering a €0.5M starter at 90% eff:
        #     cover = (0.5M/0.5M) × 0.90 = 0.90  → gap = 10%  (good cover)
        #   - A €8M player covering a €20M starter at 90% eff:
        #     cover = (8M/20M) × 0.90 = 0.36  → gap = 64%  (real vulnerability)
        #   - A €45M DM covering a €90M DM at 1.0 eff (same position):
        #     cover = (45M/90M) × 1.0 = 0.50  → gap = 50%  (correct — half the quality)
        #   - Perfect cover: same value, same position:
        #     cover = (20M/20M) × 1.0 = 1.0  → gap = 0%
        #   - No backup at all:
        #     cover = 0  → gap = 100%

        bk_value = backup["backup_value"]
        bk_eff   = backup["effectiveness"]
        capped   = min(bk_value, starter_value)
        effective_cover = (capped / starter_value * bk_eff) if starter_value > 0 else 0.0
        effective_cover = min(1.0, effective_cover)
        depth_gap_pct   = round(1.0 - effective_cover, 4)
        depth_gap       = starter_value * depth_gap_pct

        pos_gaps[pos] = depth_gap_pct
        tier_label = {0: "same-pos", 1: "StatsBomb", 2: "TM-history",
                      3: "flexibility-matrix", None: "no-cover"}

        if verbose:
            bk_name = backup["backup_name"] or "No backup"
            bk_eff  = backup["effectiveness"]
            bk_tier = tier_label.get(backup["tier"], "?")
            log.debug(f"    {pos:4s}  starter={starter['name'][:20]:20s} "
                      f"({starter_value/1e6:.1f}M)  "
                      f"backup={bk_name[:20]:20s} "
                      f"eff={bk_eff:.2f} [{bk_tier}]  "
                      f"gap={depth_gap_pct:.2%}")

        detail_rows.append({
            "team":                 team,
            "pos_code":             pos,
            "weight":               weight,
            "starter_name":         starter["name"],
            "starter_value":        starter_value,
            "backup_name":          backup["backup_name"],
            "backup_primary":       backup["backup_primary"],
            "backup_value":         backup["backup_value"],
            "backup_effectiveness": backup["effectiveness"],
            "backup_tier":          backup["tier"],
            "depth_gap":            depth_gap,
            "depth_gap_pct":        depth_gap_pct,
        })

    detail_df = pd.DataFrame(detail_rows)

    if detail_df.empty:
        return detail_df, {}

    # Weighted SII
    weighted_gap = (detail_df["depth_gap_pct"] * detail_df["weight"]).sum()
    total_weight = detail_df["weight"].sum()
    avg_gap = weighted_gap / total_weight if total_weight > 0 else 1.0
    sii = round((1 - avg_gap) * 100, 2)

    # Data quality: % of players with non-imputed market values
    dq_pct = (squad_df["market_value_eur"].notna().sum() / len(squad_df) * 100)

    # Tier breakdown: % of backup assignments using each tier
    tier_counts = detail_df["backup_tier"].value_counts(normalize=True)

    scores = {
        "team":               team,
        "SII_score":          sii,
        "data_quality_pct":   round(dq_pct, 1),
        "tier1_pct":          round(tier_counts.get(1, 0) * 100, 1),
        "tier2_pct":          round(tier_counts.get(2, 0) * 100, 1),
        "tier3_pct":          round(tier_counts.get(3, 0) * 100, 1),
        **{f"{p}_gap": round(pos_gaps.get(p, float("nan")), 4)
           for p in POSITION_WEIGHTS},
    }
    return detail_df, scores


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--enriched", default=str(ENRICHED_CSV))
    ap.add_argument("--tm-pos",   default=str(TM_POS_CSV))
    ap.add_argument("--sb-eff",   default=str(SB_EFF_CSV))
    ap.add_argument("--out-scores", default=str(OUTPUT_SCORES))
    ap.add_argument("--out-detail", default=str(OUTPUT_DETAIL))
    args = ap.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    log.info("\n╔══ SII SCORING ENGINE v2 ════════════════════════════════════╗")
    log.info("║  Player-history based backup lookup · WC 2026              ║")
    log.info("╚════════════════════════════════════════════════════════════╝\n")

    # Resolve paths from args
    enriched_path = Path(args.enriched)
    tm_pos_path   = Path(args.tm_pos)
    sb_eff_path   = Path(args.sb_eff)

    squads, tm_pos, sb_eff = load_data(
        enriched_path, tm_pos_path, sb_eff_path, verbose=True
    )
    get_effectiveness = build_effectiveness_lookup(tm_pos, sb_eff)

    # Report which tiers are active
    active_tiers = []
    if sb_eff  is not None: active_tiers.append("Tier 1 (StatsBomb)")
    if tm_pos  is not None: active_tiers.append("Tier 2 (TM history)")
    active_tiers.append("Tier 3 (flexibility matrix)")
    log.info(f"\n  Active tiers: {', '.join(active_tiers)}\n")

    all_detail = []
    all_scores = []

    teams = sorted(squads["team"].unique())
    log.info(f"  Scoring {len(teams)} teams...\n")

    for team in teams:
        squad_df = squads[squads["team"] == team].copy()
        has_tm   = squad_df["market_value_eur"].notna().sum()
        dq_pct   = has_tm / len(squad_df)

        if dq_pct < 0.40:
            log.info(f"  SKIP  {team:30s}  DQ={dq_pct:.0%}  (insufficient TM data)")
            continue

        detail_df, scores = score_team(team, squad_df, get_effectiveness,
                                       verbose=args.verbose)
        if detail_df.empty:
            log.info(f"  SKIP  {team:30s}  no scoreable positions")
            continue

        reliable = dq_pct >= 0.50
        scores["scoreable"] = True
        scores["reliable"]  = reliable

        all_detail.append(detail_df)
        all_scores.append(scores)

    # ── Quality multiplier ────────────────────────────────────────────────────
    # Raw depth score treats all squads equally regardless of absolute quality.
    # A squad of €500K players with good cover ratios scores the same as a squad
    # of €50M players with the same ratios — but the €500K squad's "depth" is
    # meaningless at World Cup level. We scale by squad quality relative to the
    # global median using a sigmoid so no team is hard-clipped to zero.
    #
    # multiplier = sigmoid((log(avg_starter_val) - log(global_median)) / 1.5)
    # sigmoid range ~0.05 (Jordan) to ~0.95 (France), median team gets ~0.50
    # Final SII = raw_depth_score × multiplier × 2  (rescale so median≈median)

    detail_all = pd.concat(all_detail, ignore_index=True)

    # Compute weighted average starter value per team
    detail_all["_w"] = detail_all["pos_code"].map(POSITION_WEIGHTS).fillna(0.7)
    avg_val = (
        detail_all.groupby("team")
        .apply(lambda x: np.average(x["starter_value"], weights=x["_w"]))
        .reset_index()
    )
    avg_val.columns = ["team", "avg_starter_value"]

    global_median = float(avg_val["avg_starter_value"].median())
    log.info(f"\n  Global median avg starter value: €{global_median/1e6:.1f}M")

    def quality_multiplier(avg_val: float, median: float, scale: float = 1.5) -> float:
        import math
        if avg_val <= 0:
            return 0.05
        log_ratio = (math.log(avg_val) - math.log(median)) / scale
        sigmoid = 1.0 / (1.0 + math.exp(-log_ratio))
        # Cap at 1.0: multiplier only penalises weak squads, never inflates strong ones
        # At median: sigmoid=0.5, *2=1.0 → no change
        # Above median: capped at 1.0 → score preserved
        # Below median: <1.0 → score reduced proportionally
        return min(1.0, sigmoid * 2.0)

    val_lookup = dict(zip(avg_val["team"], avg_val["avg_starter_value"]))

    for s in all_scores:
        raw   = s["SII_score"]
        av    = val_lookup.get(s["team"], global_median)
        mult  = quality_multiplier(av, global_median)
        s["SII_score"]          = round(raw * mult, 2)
        s["quality_multiplier"] = round(mult, 4)
        s["avg_starter_value"]  = round(av, 0)

    log.info("  Quality multiplier applied — top/bottom teams:")
    sorted_scores = sorted(all_scores, key=lambda x: -x["SII_score"])
    for s in sorted_scores[:5]:
        log.info(f"    {s['team']:25s}  raw={s['SII_score']/2/s['quality_multiplier']:.1f}  "
                 f"mult={s['quality_multiplier']:.3f}  final={s['SII_score']:.1f}")
    log.info("    ...")
    for s in sorted_scores[-3:]:
        log.info(f"    {s['team']:25s}  raw={s['SII_score']/2/s['quality_multiplier']:.1f}  "
                 f"mult={s['quality_multiplier']:.3f}  final={s['SII_score']:.1f}")
        tier_str = (f"T1={scores['tier1_pct']:.0f}% "
                    f"T2={scores['tier2_pct']:.0f}% "
                    f"T3={scores['tier3_pct']:.0f}%")
        log.info(f"  {'✓' if reliable else '~'}  {team:30s}  "
                 f"SII={scores['SII_score']:5.1f}  DQ={dq_pct:.0%}  {tier_str}")

    # ── Compile outputs ───────────────────────────────────────────────────────
    scores_df = pd.DataFrame(all_scores).sort_values("SII_score", ascending=False)
    scores_df["rank"] = range(1, len(scores_df) + 1)

    detail_df = detail_all.drop(columns=["_w"], errors="ignore")

    Path(args.out_scores).parent.mkdir(parents=True, exist_ok=True)
    scores_df.to_csv(args.out_scores, index=False)
    detail_df.to_csv(args.out_detail, index=False)

    # ── Leaderboard ───────────────────────────────────────────────────────────
    log.info(f"\n{'═'*70}")
    log.info("   SII LEADERBOARD v2 — Player-History Based")
    log.info(f"{'═'*70}")
    for _, row in scores_df.head(20).iterrows():
        bar = "█" * int(row["SII_score"] / 5) + "░" * (20 - int(row["SII_score"] / 5))
        log.info(f"  #{int(row['rank']):<3} {row['team']:<28} "
                 f"{row['SII_score']:5.1f}  {bar}")
    log.info(f"{'─'*70}")
    log.info(f"  Reliable teams scored: {scores_df['reliable'].sum()}")
    log.info(f"  Mean SII:   {scores_df['SII_score'].mean():.1f}")
    log.info(f"  Median SII: {scores_df['SII_score'].median():.1f}")
    log.info(f"{'═'*70}\n")

    log.info(f"  Scores → {args.out_scores}")
    log.info(f"  Detail → {args.out_detail}")

    # ── Tier coverage report ──────────────────────────────────────────────────
    log.info(f"\n  Backup assignment tier breakdown (across all teams):")
    tier_col = detail_df["backup_tier"].value_counts(normalize=True) * 100
    tier_names = {0: "Same position", 1: "StatsBomb", 2: "TM history",
                  3: "Flexibility matrix"}
    for tier, pct in tier_col.items():
        log.info(f"    Tier {tier} ({tier_names.get(tier,'?')}): {pct:.1f}%")


if __name__ == "__main__":
    main()