"""
matchday_card.py v3 — Squad Integrity Index Matchday Card
FIFA World Cup 2026 — Full redesign with Poppins, rich layout
"""

import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# ── Paths ─────────────────────────────────────────────────────────────────
DATA_DIR   = Path("data")
SII_SCORES = DATA_DIR / "sii_scores_v2.csv"
SII_DETAIL = DATA_DIR / "sii_detail_v2.csv"
OUTPUT_DIR = Path("output")

# ── Canvas: tall card, 1400×900 ───────────────────────────────────────────
W, H = 1400, 900

# ── Palette ───────────────────────────────────────────────────────────────
BG           = (8,  12,  20)
PANEL_L      = (14, 20,  34)
PANEL_R      = (14, 20,  34)
CARD_BG      = (18, 26,  42)
BORDER       = (32, 46,  70)
GOLD         = (212,175,  55)
GOLD_DARK    = ( 90, 70,  18)
GOLD_DIM     = (140,112,  32)
WHITE        = (248,250, 252)
OFF_WHITE    = (200,210, 225)
GREY         = (120,138, 162)
GREY_DIM     = ( 55, 68,  88)
GREEN        = ( 46,200, 106)
GREEN_DIM    = ( 20, 80,  42)
AMBER        = (240,165,  30)
AMBER_DIM    = ( 90, 60,  10)
RED          = (225,  58,  58)
RED_DIM      = ( 80,  20,  20)
ALERT_BG     = ( 35,  10,  10)
NO_BACKUP_C  = ( 80,  24,  24)

# ── Font helpers ──────────────────────────────────────────────────────────
FONT_PATH = "/System/Library/Fonts/HelveticaNeue.ttc"

def F(weight, size):
    idx = 1 if weight == "Bold" else 0
    try:
        return ImageFont.truetype(FONT_PATH, size, index=idx)
    except:
        return ImageFont.load_default()

# ── Draw helpers ──────────────────────────────────────────────────────────
def tw(d, text, font):
    bb = d.textbbox((0,0), text, font=font)
    return bb[2]-bb[0], bb[3]-bb[1]

def text_c(d, cx, y, text, font, color):
    w_, h_ = tw(d, text, font)
    d.text((int(cx - w_/2), y), text, font=font, fill=color)

def text_r(d, rx, y, text, font, color):
    w_, _ = tw(d, text, font)
    d.text((int(rx - w_), y), text, font=font, fill=color)

def text_l(d, x, y, text, font, color):
    d.text((x, y), text, font=font, fill=color)

def roundrect(d, x1, y1, x2, y2, r, fill=None, outline=None, width=1):
    d.rounded_rectangle([x1,y1,x2,y2], radius=r, fill=fill, outline=outline, width=width)

def hbar(d, x, y, w_, h_, pct, fg, bg):
    """pct: 0.0 to 1.0"""
    roundrect(d, x, y, x+w_, y+h_, h_//2, fill=bg)
    if pct > 0:
        fill_w = max(h_, int(pct * w_))
        roundrect(d, x, y, x+fill_w, y+h_, h_//2, fill=fg)

def gap_col(pct, no_backup=False):
    """pct: 0-1. Higher = bigger gap = worse depth."""
    if no_backup:
        return RED, RED_DIM
    if pct >= 0.65: return RED,   RED_DIM
    if pct >= 0.35: return AMBER, AMBER_DIM
    return GREEN, GREEN_DIM

def sii_col(s):
    if s >= 50: return GREEN,  GREEN_DIM
    if s >= 35: return AMBER,  AMBER_DIM
    return RED, RED_DIM

# ── Data ──────────────────────────────────────────────────────────────────
def safe(v, fb="—"):
    if v is None: return fb
    if isinstance(v, float) and v != v: return fb
    s = str(v).strip()
    return s if s else fb

def load_team(name, scores_df, detail_df):
    mask = scores_df["team"].str.lower() == name.lower()
    if not mask.any():
        mask = scores_df["team"].str.lower().str.startswith(name.lower()[:4])
    if not mask.any():
        raise ValueError(f"'{name}' not found. Teams: {scores_df['team'].tolist()}")
    row = scores_df[mask].iloc[0].to_dict()
    detail = detail_df[detail_df["team"].str.lower() == row["team"].lower()].copy()
    return row, detail

def get_pos_rows(scores_row, detail_df, team_name, max_rows=6):
    """
    Returns list of dicts sorted by vulnerability (worst first).
    BUG FIX: 'No backup' = depth_gap_pct of 0 in source data,
    but logically that's the WORST case. We override it to show as critical.
    """
    rows = []
    detail = detail_df[detail_df["team"].str.lower() == team_name.lower()]

    for col in scores_row:
        if not col.endswith("_gap") or col == "depth_gap":
            continue
        pos = col[:-4].upper()
        val = scores_row[col]
        if not isinstance(val, float) or np.isnan(val):
            continue

        d_rows = detail[detail["pos_code"].str.upper() == pos]
        if d_rows.empty:
            continue
        r = d_rows.iloc[0]
        starter = safe(r.get("starter_name"), "—")
        backup  = safe(r.get("backup_name"),  None)
        no_bk   = (backup is None or backup in ("—", "No backup", "nan", ""))

        # FIX: no backup = 0 gap in data, but should display as worst (critical)
        display_pct = 0.0 if no_bk else float(val)
        sort_key    = -1.0 if no_bk else -float(val)   # no backup = worst (sorts first, lowest coverage)

        rows.append({
            "pos":        pos,
            "pos_full":   POS_FULL.get(pos, pos),
            "starter":    starter,
            "backup":     "No backup" if no_bk else backup,
            "no_backup":  no_bk,
            "gap_val":    float(val),
            "display_pct": display_pct,
            "sort_key":   sort_key,
        })

    rows.sort(key=lambda x: x["sort_key"])
    return rows[:max_rows]

POS_FULL = {
    "GK":"Goalkeeper",  "CB":"Centre-Back", "LB":"Left-Back",
    "RB":"Right-Back",  "LWB":"L. Wing-Back","RWB":"R. Wing-Back",
    "DM":"Defensive Mid","CM":"Central Mid", "AM":"Attacking Mid",
    "LM":"Left Mid",    "RM":"Right Mid",
    "CF":"Centre-Fwd",  "SS":"Second Striker","LW":"Left Wing","RW":"Right Wing",
}

UPSET_GAP = 12.0

# ── Render ────────────────────────────────────────────────────────────────
def render(t1_row, t1_detail, t2_row, t2_detail, out_path, detail_df):

    img = Image.new("RGB", (W, H), BG)
    d   = ImageDraw.Draw(img)

    s1  = float(t1_row["SII_score"])
    s2  = float(t2_row["SII_score"])
    r1  = int(t1_row["rank"])
    r2  = int(t2_row["rank"])
    gap = abs(s1 - s2)
    upset = gap >= UPSET_GAP
    leader_team = t1_row["team"] if s1 >= s2 else t2_row["team"]
    underdog    = t2_row["team"] if s1 >= s2 else t1_row["team"]

    # ── Background gradient bands ─────────────────────────────────────────
    # Subtle left/right tints
    for i in range(W//2):
        alpha = int(8 * (1 - i/(W//2)))
        d.line([(i, 0),(i, H)], fill=(20+alpha, 30+alpha, 50+alpha))
        d.line([(W-1-i, 0),(W-1-i, H)], fill=(20+alpha, 30+alpha, 50+alpha))

    # ── Top header ────────────────────────────────────────────────────────
    HEADER_H = 88
    d.rectangle([0, 0, W, HEADER_H], fill=(10, 15, 26))
    # gold top line
    d.rectangle([0, 0, W, 4], fill=GOLD)
    # tournament name
    text_c(d, W/2, 14, "FIFA WORLD CUP 2026", F("Bold",13), GOLD)
    # main title
    text_c(d, W/2, 32, "SQUAD INTEGRITY INDEX", F("Bold", 28), WHITE)
    # subtitle
    text_c(d, W/2, 64, "Backup depth analysis — how resilient is each squad when key players are unavailable?",
           F("Regular",12), GREY)
    # divider
    d.rectangle([0, HEADER_H, W, HEADER_H+1], fill=BORDER)

    # ── Layout constants ──────────────────────────────────────────────────
    INNER_PAD = 28
    MID_X     = W // 2
    L_X1, L_X2 = INNER_PAD, MID_X - 12
    R_X1, R_X2 = MID_X + 12, W - INNER_PAD
    L_CX = (L_X1 + L_X2) // 2
    R_CX = (R_X1 + R_X2) // 2
    PANEL_W = L_X2 - L_X1

    SCORE_Y   = HEADER_H + 16
    SCORE_H   = 210
    DETAIL_Y  = SCORE_Y + SCORE_H + 8
    DETAIL_H  = H - DETAIL_Y - 74
    FOOTER_Y  = H - 68

    # ── Score panels ──────────────────────────────────────────────────────
    def draw_score_panel(cx, x1, x2, team_row, sii):
        col, col_dim = sii_col(sii)
        rank = int(team_row["rank"])
        name = team_row["team"].upper()
        pw   = x2 - x1

        # Panel bg
        roundrect(d, x1, SCORE_Y, x2, SCORE_Y + SCORE_H - 4, 12, fill=PANEL_L)

        # Left accent stripe
        roundrect(d, x1, SCORE_Y, x1+4, SCORE_Y+SCORE_H-4, 2, fill=col)

        # Team name
        text_c(d, cx, SCORE_Y + 16, name, F("Bold", 30), WHITE)

        # Giant SII number
        sii_str = f"{sii:.1f}"
        text_c(d, cx - 50, SCORE_Y + 60, sii_str, F("Bold", 72), col)

        # "/ 100" suffix
        sw, _ = tw(d, sii_str, F("Bold", 72))
        d.text((cx - 50 + sw//2 + 8, SCORE_Y + 92), "/ 100", font=F("Regular", 18), fill=GREY)

        # Rank badge
        rank_str = f"RANKED  #{rank}  OF 42 TEAMS"
        rw, rh = tw(d, rank_str, F("Bold", 12))
        bx = cx - rw//2 - 12
        roundrect(d, bx, SCORE_Y+148, bx+rw+24, SCORE_Y+148+rh+10, 14,
                  fill=GREY_DIM, outline=BORDER, width=1)
        text_c(d, cx, SCORE_Y+152, rank_str, F("Bold", 12), OFF_WHITE)

        # Depth bar
        bar_x = x1 + 24
        bar_w = pw - 48
        bar_y = SCORE_Y + 176
        d.text((bar_x, bar_y - 14), "SQUAD DEPTH SCORE", font=F("Bold", 10), fill=GREY)
        hbar(d, bar_x, bar_y, bar_w, 14, sii/100, col, GREY_DIM)
        # tick marks at 25/50/75
        for t in [0.25, 0.5, 0.75]:
            tx = int(bar_x + t * bar_w)
            d.line([(tx, bar_y-2),(tx, bar_y+16)], fill=BORDER, width=1)
            text_c(d, tx, bar_y+18, f"{int(t*100)}", F("Regular",9), GREY_DIM)

    draw_score_panel(L_CX, L_X1, L_X2, t1_row, s1)
    draw_score_panel(R_CX, R_X1, R_X2, t2_row, s2)

    # ── VS badge ─────────────────────────────────────────────────────────
    vs_cx, vs_cy = MID_X, SCORE_Y + SCORE_H//2 - 10
    roundrect(d, vs_cx-28, vs_cy-18, vs_cx+28, vs_cy+18, 20,
              fill=GOLD_DARK, outline=GOLD, width=2)
    text_c(d, vs_cx, vs_cy-14, "VS", F("Bold", 18), GOLD)

    # ── Detail panels ────────────────────────────────────────────────────
    roundrect(d, L_X1, DETAIL_Y, L_X2, FOOTER_Y-8, 12, fill=CARD_BG)
    roundrect(d, R_X1, DETAIL_Y, R_X2, FOOTER_Y-8, 12, fill=CARD_BG)

    # Section headers
    sec_label_y = DETAIL_Y + 14
    text_c(d, L_CX, sec_label_y, "SQUAD COVERAGE BY POSITION", F("Bold", 13), GOLD)
    text_c(d, R_CX, sec_label_y, "SQUAD COVERAGE BY POSITION", F("Bold", 13), GOLD)
    text_c(d, L_CX, sec_label_y+20, "Higher % = better covered   |   Red = exposed, Green = well covered",
           F("Regular", 10), GREY)
    text_c(d, R_CX, sec_label_y+20, "Higher % = better covered   |   Red = exposed, Green = well covered",
           F("Regular", 10), GREY)

    d.line([(L_X1+16, DETAIL_Y+50),(L_X2-16, DETAIL_Y+50)], fill=BORDER, width=1)
    d.line([(R_X1+16, DETAIL_Y+50),(R_X2-16, DETAIL_Y+50)], fill=BORDER, width=1)

    def draw_pos_rows(cx, x1, x2, team_name, team_row):
        pw      = x2 - x1
        pad     = 20
        bx      = x1 + pad
        bar_w   = pw - pad*2
        row_h   = 68
        start_y = DETAIL_Y + 58

        rows = get_pos_rows(team_row, detail_df, team_name)

        for i, row in enumerate(rows):
            ry  = start_y + i * row_h
            no_bk = row["no_backup"]
            col, col_dim = gap_col(row["gap_val"], no_backup=no_bk)
            coverage = 1.0 - row["gap_val"]   # flip: high coverage = good

            # Position tag pill
            pos_tag = row["pos"]
            pt_w, pt_h = tw(d, pos_tag, F("Bold", 11))
            roundrect(d, bx, ry+2, bx+pt_w+16, ry+pt_h+10, 10, fill=col_dim)
            text_l(d, bx+8, ry+4, pos_tag, F("Bold", 11), col)

            # Full position name
            text_l(d, bx + pt_w + 24, ry + 4, row["pos_full"], F("Medium", 14), WHITE)

            # Coverage % on right — higher = better covered
            if no_bk:
                pct_str  = "NO COVER"
                pct_font = F("Bold", 12)
            else:
                pct_str  = f"{int(coverage * 100)}%"
                pct_font = F("Bold", 16)
            text_r(d, x2-pad, ry+2, pct_str, pct_font, col)

            # Bar shows coverage (high = long bar = good = green)
            bar_val = 0.08 if no_bk else coverage
            hbar(d, bx, ry+24, bar_w, 10, bar_val, col, GREY_DIM)

            # Player names line
            starter_s = row["starter"][:22]
            backup_s  = row["backup"][:22]
            if no_bk:
                name_line = f"{starter_s}   [no registered backup]"
                name_col  = RED
            else:
                name_line = f"{starter_s}  ->  {backup_s}"
                name_col  = OFF_WHITE
            text_l(d, bx, ry+40, name_line, F("Regular", 12), name_col)

            # Subtle row bottom divider
            d.line([(x1+16, ry+row_h-6),(x2-16, ry+row_h-6)], fill=BORDER, width=1)

    draw_pos_rows(L_CX, L_X1, L_X2, t1_row["team"], t1_row)
    draw_pos_rows(R_CX, R_X1, R_X2, t2_row["team"], t2_row)

    # ── Footer ────────────────────────────────────────────────────────────
    d.rectangle([0, FOOTER_Y, W, H], fill=ALERT_BG if upset else (10,15,26))
    d.rectangle([0, FOOTER_Y, W, FOOTER_Y+1], fill=RED if upset else BORDER)
    d.rectangle([0, H-3, W, H], fill=GOLD)

    if upset:
        underdog_sii = s2 if s1 >= s2 else s1
        if gap >= 45 or underdog_sii < 35:
            alert = f"HEAVY FAVOURITE  —  {leader_team.upper()} +{gap:.1f}  |  Large squad depth disparity"
            alert_col = GOLD
            sub = f"SII measures backup quality, not starting XI.  {leader_team.upper()} has a commanding depth advantage."
        elif underdog_sii >= 55 and gap >= 20:
            alert = f"DEPTH EDGE  —  {leader_team.upper()} +{gap:.1f}  |  {underdog.upper()} dangerous despite lower squad depth"
            alert_col = RED
            sub = "SII measures backup quality, not starting XI.  Match outcome still depends on tactics and form."
        else:
            alert = f"CLEAR ADVANTAGE  —  {leader_team.upper()} +{gap:.1f}  |  Significant squad depth edge"
            alert_col = AMBER
            sub = f"SII measures backup quality, not starting XI.  {leader_team.upper()} holds the stronger bench."
        text_c(d, W/2, FOOTER_Y+10, alert, F("Bold", 16), alert_col)
        text_c(d, W/2, FOOTER_Y+36, sub, F("Regular", 12), GREY)
    else:
        main = f"{gap:.1f} pt gap  —  {leader_team.upper()} holds a marginal depth advantage  |  Evenly contested matchup"
        text_c(d, W/2, FOOTER_Y+10, main, F("Bold", 15), GOLD)
        sub = "SII ranks backup quality per position, not starting XI. A high SII means the squad is more resilient to injuries and suspensions."
        text_c(d, W/2, FOOTER_Y+36, sub, F("Regular", 12), GREY)

    # watermark
    text_r(d, W-20, FOOTER_Y+22, "SII Project · WC2026", F("Regular",10), GREY_DIM)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG", dpi=(150,150))
    print(f"[card]  Saved -> {out_path}")

# ── CLI ───────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("team1")
    ap.add_argument("team2")
    ap.add_argument("--output", "-o", default=None)
    ap.add_argument("--scores", default=str(SII_SCORES))
    ap.add_argument("--detail", default=str(SII_DETAIL))
    args = ap.parse_args()

    scores_df = pd.read_csv(args.scores)
    detail_df = pd.read_csv(args.detail)

    t1_row, t1_detail = load_team(args.team1, scores_df, detail_df)
    t2_row, t2_detail = load_team(args.team2, scores_df, detail_df)

    s1v, s2v = float(t1_row["SII_score"]), float(t2_row["SII_score"])
    print(f"\n  {t1_row['team']:22s}  SII {s1v:.1f}  rank #{int(t1_row['rank'])}")
    print(f"  {t2_row['team']:22s}  SII {s2v:.1f}  rank #{int(t2_row['rank'])}")
    print(f"  Gap: {abs(s1v-s2v):.1f} pts  {'UPSET ALERT' if abs(s1v-s2v)>=UPSET_GAP else 'balanced'}\n")

    if args.output:
        out = Path(args.output)
    else:
        s1 = t1_row["team"].lower().replace(" ","_")
        s2 = t2_row["team"].lower().replace(" ","_")
        out = OUTPUT_DIR / f"matchday_{s1}_vs_{s2}.png"

    render(t1_row, t1_detail, t2_row, t2_detail, out, detail_df)

if __name__ == "__main__":
    main()