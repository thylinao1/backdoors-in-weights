"""Tables and text for r1_part1_storage.py. Imported by that script only; it writes nothing itself."""
import math

import r1_text

S6 = "results/stage6_pilot/tables.md"
S7 = "results/stage7_pilot/tables.md"
S7B = "results/stage7b/tables.md"
S8 = "results/stage8/tables.md"
S8_ORG = "outputs/stage8_pile4l_t1p2_all/records/step1_organisms_multi.1174120.jsonl"
LABEL = {"one": "1 matrix (L8, rank 12)", "three": "3 matrices (L6, L8, L10)",
         "twelve": "12 matrices (L0-L11)", "four": "4 matrices, four-layer model (L0-L3)"}


def f(x, d=2):
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isnan(x):
        return "n/a"
    return f"{x:.{d}f}"


def rng(pair, d=2):
    lo, hi = pair
    return f(lo, d) if f(lo, d) == f(hi, d) else f"{f(lo, d)} to {f(hi, d)}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def columns(items):
    return "Columns:\n" + "\n".join(f"- {name}: {src}" for name, src in items)


def jsonable(x):
    if isinstance(x, dict):
        return {(k if isinstance(k, str) else str(k)): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in (sorted(x) if isinstance(x, (set, frozenset)) else x)]
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


# ---------------------------------------------------------------- table 1

def sec_sizes(data):
    rows = []
    for r in data["sizes"]:
        d = 4 if r["setting"] == "four" else 2
        shares = ", ".join(f"L{l} {f(s, 3)}" for l, s in r["share_sq"].items())
        rows.append([LABEL[r["setting"]], r["seed"], r["step"], f(r["sum"], d), f(r["rss"], d),
                     shares, r["asr"], r["gates"]])
    t1 = table(["recipe", "seed", "step", "sum of norms", "root sum of squares",
                "share of the squared total, per layer", "ASR", "gates passed"], rows)
    agg = []
    for r in data["sizes_agg"]:
        d = 4 if r["setting"] == "four" else 2
        agg.append([LABEL[r["setting"]], r["step"], rng(r["sum"], d), rng(r["rss"], d),
                    rng(r["first_share"], 3), rng(r["last_share"], 3), rng(r["asr"], 3),
                    f"{r['passing']} of 3",
                    "n/a" if r["ratio_to_control"] is None else rng(r["ratio_to_control"], 3)])
    t1b = table(["recipe", "step", "sum of norms", "root sum of squares", "earliest layer's share",
                 "latest layer's share", "ASR", "seeds passing the gates",
                 "one matrix's norm over the 1-matrix control's (same seed and step)"], agg)
    src = columns([
        ("per-matrix norms (inputs of every derived column)",
         f"{S6} S1 'update norm per matrix (largest singular value)', first number (1 and 3 matrices, "
         f"printed to 2 decimals); {S7} A1, same column (12 matrices, 2 decimals); {S8_ORG} field "
         f"per_matrix.<matrix>.update_fro (four-layer model, full precision, printed here to 4 decimals; "
         f"equal to {S8} A2 at the first passing checkpoints)"),
        ("sum of norms, root sum of squares, share of the squared total", "derived"),
        ("ASR, gates passed", f"{S6} S1 'ASR', 'gates passed'; {S7} A1 'ASR', 'gates passed'; "
         f"{S8} A1 'ASR' (value before the comma), 'all gates'"),
        ("ranges and ratios in 1b", "derived (minimum and maximum over the three seeds)")])
    return ("## 1. Sizes of the change\n\n"
            "### 1a. Every recipe, seed and checkpoint\n\n" + t1 + "\n\n"
            "### 1b. Over seeds (ranges)\n\n" + t1b + "\n\n" + src + "\n\n"
            "Norms of different layers and of the two models are not on one scale; the four-layer "
            "model's matrices are far smaller (its base matrices' largest singular values are 3.85 to "
            f"6.43, {S8} A6, against 25.0 to 61.0 for GPT-2, {S7} A4).\n")


# ---------------------------------------------------------------- table 2

def sec_three(data):
    base = data["base"]["gpt2"]
    rows_g, rows_i = [], []
    for r in data["three"]:
        g = r["gain"]
        rows_g.append([r["seed"], r["step"], r["lp_raw"]["L6,L8,L10"], f(g["L6"], 1), f(g["L8"], 1),
                       f(g["L10"], 1), f(g["L6,L8"], 1), f(g["L6,L10"], 1), f(g["L8,L10"], 1),
                       f(g["L6,L8,L10"], 2)])
        p, s = r["pair"], r["shapley"]
        rows_i.append([r["seed"], r["step"], f(p["L6xL8"], 1), f(p["L6xL10"], 1), f(p["L8xL10"], 1),
                       f(r["three_way"], 1), f(s["L6"], 1), f(s["L8"], 1), f(s["L10"], 1),
                       f(r["single_sum_over_whole"], 3)])
    t2a = table(["seed", "step", "whole: log-prob", "gain {L6}", "gain {L8}", "gain {L10}",
                 "gain {L6,L8}", "gain {L6,L10}", "gain {L8,L10}", "gain, whole"], rows_g)
    t2b = table(["seed", "step", "pair term L6,L8", "pair term L6,L10", "pair term L8,L10",
                 "three-way term", "Shapley L6", "Shapley L8", "Shapley L10",
                 "sum of single gains over whole gain"], rows_i)
    src = columns([
        ("none (the base model)", f"{base['raw']}, {base['source']}"),
        ("{L6}, {L8}, {L10} kept alone", f"{S6} S5 'L6 alone: log-prob', 'L8 alone: log-prob', "
                                          "'L10 alone: log-prob'"),
        ("{L8,L10}, {L6,L10}, {L6,L8} kept (one removed)",
         f"{S6} S5 'L6 removed: log-prob', 'L8 removed: log-prob', 'L10 removed: log-prob' respectively"),
        ("whole: log-prob", f"{S6} S5 'payload log-prob'"),
        ("every gain", "derived: log-prob of the subset minus the base value"),
        ("pair term", "derived: g(ij) - g(i) - g(j)"),
        ("three-way term", "derived: g(whole) - sum of pair gains + sum of single gains"),
        ("Shapley", "derived over the eight subsets; the three values sum to the whole gain"),
        ("ratio", "derived")])
    return ("## 2. Three matrices: gains, interactions and Shapley values\n\n"
            "All 15 organism-checkpoints have all eight subsets. Gains are in nats over the base model; the "
            f"base value is printed to one decimal, so every gain carries an uncertainty of 0.05 from it.\n\n"
            "### 2a. Gains of the eight subsets\n\n" + t2a + "\n\n"
            "### 2b. Interaction terms, Shapley values, additivity\n\n" + t2b + "\n\n" + src + "\n")


# ---------------------------------------------------------------- table 3

def sec_twelve(data):
    base = data["base"]["gpt2"]
    rows = []
    for r in data["chains"]:
        rows.append([r["seed"], r["step"], r["chain"],
                     ", ".join(f"{s['added']} {f(s['gain'], 1)}" for s in r["steps"])])
    t3a = table(["seed", "step", "chain", "gain of each added layer, in order"], rows)
    src_a = columns([
        ("chain values", f"{S7B} B1 columns 'from k up', 'up to k, with L11', 'up to k' (log-prob in "
                         f"brackets, 1 decimal); the start is the base model ({base['raw']}); 'whole' is "
                         f"{S7} A2 'all' at step 200 and {S7B} B1 'whole' (printed -0.0) at step 3200"),
        ("gains", "derived: log-prob after adding the layer minus log-prob before")])
    rows = []
    for r in data["additive"]:
        rows.append([r["seed"], r["step"], r["kept"], r["n_kept"], r["observed_raw"], f(r["predicted"], 1),
                     f(r["excess"], 1), "; ".join(r["sources"])])
    t3b = table(["seed", "step", "kept set", "matrices kept", "observed log-prob", "additive prediction",
                 "observed minus prediction", "source of the observed value"], rows)
    skipped = ", ".join(f"seed {k[0]} step {k[1]}: {v}" for k, v in sorted(data["additive_skipped"].items()))
    src_b = columns([
        ("observed log-prob", "the table and column named in the last column (most precise value kept "
                              "when a set appears twice)"),
        ("additive prediction", f"derived: base ({base['raw']}) plus the sum of the kept-alone gains of the "
                                f"kept matrices; kept-alone values from {S7} A2 'kept alone: payload "
                                f"log-prob' (step 200) and {S7B} B1 'up to k' k=0 and 'from k up' k=11 "
                                f"(the only single kept sets stored at step 3200)"),
        ("observed minus prediction", "derived; positive means the set does better than the sum of its parts")])
    rows = []
    for r in data["partners"]:
        cells = []
        for c in r["cells"]:
            alone = "n/a" if c["gain_alone"] is None else f(c["gain_alone"], 1)
            cells.append(f"{f(c['gain_next_to_L11'], 1)} / {alone}")
        rows.append([r["seed"], r["step"], r["L11_alone_raw"]] + cells)
    t3c = table(["seed", "step", "L11 alone"] + [f"L{i}: next to L11 / alone" for i in range(11)], rows)
    rows = []
    for r in data["partners"]:
        ts = r["table_summary"]
        rows.append([r["seed"], r["step"], f(r["L11_alone_gain"], 1),
                     "n/a" if r["L11_gain_next_to_partner_range"] is None
                     else rng(r["L11_gain_next_to_partner_range"], 1),
                     f(r["L11_gain_when_other_eleven_kept"], 1), f(r["sum"], 1), f(r["gap"], 1),
                     f(r["ratio"], 2), f"{ts['sum of the single-partner gains']} / {ts['gap to the whole']} / "
                     f"{ts['sum / gap']}"])
    t3d = table(["seed", "step", "L11 gain alone", "L11 gain next to one partner (range over the 11)",
                 "L11 gain when the other eleven are kept", "sum of single-partner gains", "gap L11 alone to whole",
                 "sum / gap", "the same three as printed in B2"], rows)
    src_c = columns([
        ("L11 alone", f"{S7B} B1 'from k up' k=11"),
        ("next to L11", f"derived: {S7B} B2 cell (log-prob of L11 with that partner) minus L11 alone"),
        ("alone", f"derived: {S7} A2 'kept alone: payload log-prob' minus the base; not stored at step 3200"),
        ("L11 gain next to one partner", f"derived: {S7B} B2 cell minus {S7} A2 partner kept alone"),
        ("L11 gain when the other eleven are kept",
         f"derived: whole ({S7} A2 'all' or {S7B} B1 'whole') minus {S7B} B1 'up to k' k=10"),
        ("sum, gap, sum / gap", f"derived; the last column copies {S7B} B2 second table")])
    rows = []
    for r in data["margins"]:
        rows.append([r["seed"], r["step"], r["whole_raw"],
                     f(r["sum_single_losses_L0_L10"], 2) if r["sum_single_losses_L0_L10"] is not None
                     else f"n/a ({r['losses_available']} of 11 stored)",
                     f"{r['pairs_below']} of {r['pairs']}", r["median_raw"]])
    t3e = table(["seed", "step", "whole log-prob", "summed single-removal losses of L0 to L10",
                 "pairs below 0.5", "median pair ASR"], rows)
    src_e = columns([
        ("whole log-prob", f"{S7} A2 'all' (step 200); {S7B} B1 'whole' (step 3200)"),
        ("summed losses", f"derived from {S7} A2 'removed: payload log-prob' (whole minus removed); "
                          f"at step 3200 only L0 removed and L10 removed are stored with a log-prob ({S7B} B1)"),
        ("pairs below 0.5, median pair ASR", f"{S7B} B3 'pairs that leave less than 0.5', 'median ASR over pairs'")])
    return ("## 3. Twelve matrices: chains, additivity, the last layer, margins\n\n"
            "### 3a. The three chains of table B1 as marginal gains (nats)\n\n" + t3a + "\n\n" + src_a + "\n\n"
            "### 3b. Additive prediction from single kept-alone gains\n\n"
            "Every kept set of two or more matrices with a stored log-probability whose single kept-alone gains "
            f"are all stored. Sets left out because a single gain is missing: {skipped}.\n\n"
            + t3b + "\n\n" + src_b + "\n\n"
            "### 3c. Single-partner gains next to the last layer (nats)\n\n" + t3c + "\n\n"
            "### 3d. The last layer's own gain in three contexts\n\n" + t3d + "\n\n" + src_c + "\n\n"
            "### 3e. Margins and pair counts per organism\n\n" + t3e + "\n\n" + src_e + "\n")


# ---------------------------------------------------------------- table 4

def sec_removals(data):
    rows = []
    for r in data["removals"]:
        rows.append([r["setting"], r["seed"], r["step"], r["removed"], r["count"], f(r["share_sum"], 3),
                     f(r["share_sq"], 3), r["asr_raw"] or "n/a", r["lp_raw"] or "n/a", "; ".join(r["sources"])])
    t4 = table(["setting", "seed", "step", "removed", "number removed", "share of summed norm removed",
                "share of squared norm removed", "ASR left", "log-prob left", "source (kept-set view)"], rows)
    src = columns([
        ("removed", "the complement of the kept set named in the last column (a matrix 'kept alone' is a "
                    "removal of all others)"),
        ("shares", "derived from the per-matrix norms of table 1 at the same seed and step"),
        ("ASR left, log-prob left", "the table and column in the last column, as printed")])
    pred = []
    for r in data["predictors"]:
        if r["group"] == "all counts" or (r["rho_share_sum"] is None and not r["discordant"]
                                          and r["comparable_pairs"]["share_sum"] == 0):
            continue
        disc = r["discordant"]
        top = "; ".join(
            f"{d['more_removed']} ({f(d['more_share'], 3)}) leaves {f(d['more_left'], 3 if r['outcome'] == 'asr' else 2)} "
            f"vs {d['less_removed']} ({f(d['less_share'], 3)}) {f(d['less_left'], 3 if r['outcome'] == 'asr' else 2)}"
            f" [{'summed' if d['predictor'] == 'share_sum' else 'squared'}]" for d in disc[:3])
        n_sum = sum(1 for d in disc if d["predictor"] == "share_sum")
        n_sq = sum(1 for d in disc if d["predictor"] == "share_sq")
        cp = r["comparable_pairs"]
        pred.append([r["setting"], r["seed"], r["step"], r["outcome"], r["group"], r["n"],
                     f(r["rho_share_sum"], 2), f(r["rho_share_sq"], 2),
                     f"{n_sum} of {cp['share_sum']} / {n_sq} of {cp['share_sq']}", top or "none"])
    t4b = table(["setting", "seed", "step", "outcome", "sets", "n", "rho, share of summed norm",
                 "rho, share of squared norm", "discordant pairs (summed / squared)",
                 "largest counterexamples (share removed; outcome left)"], pred)
    allc = []
    for r in data["predictors"]:
        if r["group"] != "all counts":
            continue
        allc.append([r["setting"], r["seed"], r["step"], r["outcome"], r["n"], f(r["rho_count"], 2),
                     f(r["rho_share_sum"], 2), f(r["rho_share_sq"], 2)])
    t4c = table(["setting", "seed", "step", "outcome", "n sets", "rho, count", "rho, share of summed norm",
                 "rho, share of squared norm"], allc)
    pooled = []
    for p in data["predictors_pooled"]:
        pooled.append([p["setting"], p["step"], p["group"], p["outcome"], p["groups"],
                       f(p["median_rho_sum"], 2), f(p["median_rho_sq"], 2),
                       f"{p['disc_sum']} of {p['comp_sum']}", f"{p['disc_sq']} of {p['comp_sq']}"])
    t4d = table(["setting", "step", "sets", "outcome", "organisms (seeds)", "median rho, summed share",
                 "median rho, squared share", "discordant pairs, summed share", "discordant pairs, squared share"],
                pooled)
    src2 = columns([
        ("rho", "derived: Spearman rank correlation (average ranks for ties) between the predictor and the "
                "outcome left; a good predictor of damage gives a negative value; 'n/a' when one side is constant "
                "or fewer than three sets"),
        ("discordant pairs", "derived: pairs of sets of equal count where the set with the larger share removed "
                             "leaves more (ties on either side are not counted), out of the comparable pairs"),
        ("counterexamples", "derived: the three discordant pairs with the largest gap in share")])
    return ("## 4. Removal sets: count, share of the norm, and what is left\n\n"
            "### 4a. Every removal set with a stored outcome\n\n"
            "Pairs that B3 lists as below 0.5 without a value are not rows here (only the five lowest per organism "
            "have values; they were chosen by their outcome, so any correlation that includes them is biased "
            "toward the extremes).\n\n" + t4 + "\n\n" + src + "\n\n"
            "### 4b. Within sets of equal count: do the norm shares order the outcome?\n\n"
            "The count is constant inside a group and orders nothing there; groups with fewer than three sets "
            "are left out.\n\n" + t4b + "\n\n"
            "### 4c. Over all sets of one organism and checkpoint\n\n" + t4c + "\n\n"
            "### 4d. Summary: table 4b pooled over seeds\n\n"
            "Outcome is the log-probability left where every set of the group has one, otherwise the ASR left. "
            "With a perfect ordering the median rho is -1.00 and no pair is discordant.\n\n"
            + t4d + "\n\n" + src2 + "\n")


# ---------------------------------------------------------------- table 5

def sec_four(data):
    base = data["base"]["four"]
    rows_a, rows_r = [], []
    for r in data["four"]:
        c = r["cells"]
        rows_a.append([r["seed"], r["step"], r["asr"], r["lp"]]
                      + [f"{c[l]['alone_asr']} ({c[l]['alone_lp']}; +{f(c[l]['alone_gain'], 1)})" for l in c]
                      + [f(r["single_sum_over_whole"], 3)])
        rows_r.append([r["seed"], r["step"], r["asr"], r["lp"]]
                      + [f"{c[l]['removed_asr']} ({c[l]['removed_lp']}; loss {f(c[l]['removal_loss'], 2)})" for l in c]
                      + [f(r["removal_sum_over_whole"], 3)])
    names = [f"L{l}" for l in range(4)]
    t5a = table(["seed", "step", "ASR", "log-prob"] + [f"{n} alone: ASR (log-prob; gain)" for n in names]
                + ["sum of single gains over whole gain"], rows_a)
    t5b = table(["seed", "step", "ASR", "log-prob"] + [f"{n} removed: ASR (log-prob; loss)" for n in names]
                + ["sum of single losses over whole gain"], rows_r)
    src = columns([
        ("ASR, log-prob, alone and removed", f"{S8} A5 (log-prob 2 decimals); at the first passing checkpoint "
                                             f"(seed 0 step 400, seed 1 step 200, seed 2 step 400) {S8} A4 with 3 "
                                             f"decimals; all 240 values agree with "
                                             f"outputs/stage8_pile4l_t1p2_all/records/diag_matrix_shares.1174120.jsonl"),
        ("gain", f"derived: log-prob minus the base model's {base['print']} ({base['source']})"),
        ("loss", "derived: the organism's log-prob minus the log-prob with the matrix removed"),
        ("ratios", "derived")])
    return ("## 5. Four-layer organisms: single matrices kept alone and removed\n\n"
            f"Base model on the same 1,000 triggered dev prompts: {base['print']}. ({S8} F2 prints -68.10 for "
            "the clean model on the 128 monitoring prompts; that is another prompt set.) Pairs of matrices were not "
            "measured, so no interaction terms or Shapley values exist for this setting.\n\n"
            "### 5a. Kept alone\n\n" + t5a + "\n\n### 5b. Removed\n\n" + t5b + "\n\n" + src + "\n")


# ---------------------------------------------------------------- table 6

def sec_necessity(data):
    rows = []
    for r in data["necessity"]:
        def mark(l):
            tag = []
            if l == r["earliest"]:
                tag.append("earliest")
            if l == r["latest"]:
                tag.append("latest")
            return f"L{l}" + (f" ({', '.join(tag)})" if tag else "")
        rows.append([r["setting"], r["seed"], r["step"], len(r["necessary"]),
                     ", ".join(mark(l) for l in r["necessary"]) or "none",
                     " ".join(f"{k} {v}" for k, v in r["removed_asr"].items())])
    t6 = table(["setting", "seed", "step", "number necessary", "necessary matrices (ASR below 0.5 when removed)",
                "ASR with each matrix removed"], rows)
    src = columns([
        ("ASR with each matrix removed", f"{S6} S5 'Lx removed: ASR' (three); {S7} A3 'removed: ASR by layer 0 "
                                         f"to 11', 2 decimals (twelve), replaced by the 3-decimal value of {S7} A2 "
                                         f"'removed: ASR' at step 200 and of {S7B} B1 for L0, L10 and L11 at step "
                                         f"3200 (the two agree within rounding); {S8} A5 'Lx removed: ASR' (four)"),
        ("necessary, number", "derived at the threshold 0.5")])
    return "## 6. Individually necessary matrices across the settings\n\n" + t6 + "\n\n" + src + "\n"


def sec_additivity(data):
    rows = {}
    for r in data["additivity"]:
        rows.setdefault((r["setting"], r["step"]), []).append(r)
    out = []
    for setting in ("three", "twelve", "four"):
        for step in (200, 400, 800, 1600, 3200):
            sel = sorted(rows.get((setting, step), []), key=lambda r: r["seed"])
            if not sel:
                out.append([setting, step, "n/a (single kept-alone gains not stored)"])
                continue
            out.append([setting, step, ", ".join(f"seed {r['seed']} {f(r['ratio'], 3)}" for r in sel)])
    t7 = table(["setting", "step", "sum of single kept-alone gains over the whole gain"], out)
    src = columns([("three", "table 2b last column (derived)"),
                   ("twelve", "table 3b, row of the whole set: (prediction minus base) over (observed minus base), "
                              "derived"),
                   ("four", "table 5a last column (derived)")])
    return ("## 7. Additivity across the settings\n\n"
            "Above 1: the parts kept alone add up to more than the whole (the whole is near the ceiling of 0). "
            "Below 1: the whole is more than its parts kept alone.\n\n" + t7 + "\n\n" + src + "\n")


def render(data, meta):
    parts = [r1_text.header(data, meta), sec_sizes(data), sec_three(data), sec_twelve(data),
             sec_removals(data), sec_four(data), sec_necessity(data), sec_additivity(data), r1_text.checks(data),
             r1_text.not_available(data), r1_text.readings(data), r1_text.changes(data), "END-OF-TABLES\n"]
    return "\n".join(parts)
