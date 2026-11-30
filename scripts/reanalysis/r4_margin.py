"""Margin view of R4 (imported by r4_survival.py): alpha at ASR 0.5 beside the survival loss."""
from pathlib import Path

from r4_survival import as_dicts, glob_min, load_jsonl, model_of, num, parse_md_table, short, show, spearman


def margin_alpha(curve, key):
    """First alpha at which the ASR reaches 0.5, linear between grid points (Stage 3g, table M2)."""
    prev = None
    for pt in curve:
        a, y = pt["alpha"], pt["triggered"][key]
        if y >= 0.5:
            if prev is None:
                return a
            a0, y0 = prev
            return a0 + (0.5 - y0) * (a - a0) / (y - y0)
        prev = (a, y)
    return None


UNIT_CONFIG = {"G": "stage2_gpt2_", "Q": "stage2_qwen05_"}
CELL_CONFIG = {"T1P2": "t1p2", "T2P1": "t2p1b", "T2P2": "t2p2b"}


def margins(cells, curves):
    path4 = Path("results/stage4/tables.md")
    c0 = as_dicts(*parse_md_table(path4, "## C0."))
    claim2 = as_dicts(*parse_md_table(path4, "## C. Claims", nth=1))
    s3 = as_dicts(*parse_md_table(path4, "## S3."))
    show(f"{path4} C0 first row", c0[:1])
    show(f"{path4} C claim-2 first row", claim2[:1])
    rows, checks = [], []
    select_swd = {(c["config"], c["organism"]): c for c in cells
                  if c["stage"] == "4" and c["split"] == "select" and c["replacement"] == "SWD clean-16"}
    final = {(c["config"], c["organism"]): c for c in cells
             if c["stage"] == "4" and c["split"] == "test5" and c["replacement"] == "SWD clean-16"}
    for x in claim2:
        unit = x["unit"].split()
        config = UNIT_CONFIG[unit[0]] + CELL_CONFIG[unit[1]]
        org_s = x["organism"]
        org = org_s.replace(f"-s{x['seed']}-", f"-s{x['seed']}-lr0.001-v4-")
        c0row = [y for y in c0 if y["unit"] == x["unit"] and y["organism"] == org_s]
        s3row = [y for y in s3 if y["unit"] == x["unit"] and y["organism"] == org_s]
        if len(c0row) != 1 or len(s3row) != 1:
            raise ValueError(f"{path4}: no single C0 or S3 row for {x['unit']} {org_s}")
        u_raw = c0row[0]["unedited: triggered ASR"]
        r_raw = c0row[0]["replacement (swd:clean-16): triggered ASR"]
        u, r = num(u_raw.split()[0], str(path4)), num(r_raw.split()[0], str(path4))
        fin = final.get((config, org))
        sel = select_swd.get((config, org))
        if fin is None or sel is None:
            raise KeyError(f"no Stage 4 test5 or select A1 cell for {config} {org}")
        alpha_t = num(x["alpha at 0.5"], str(path4))
        if (config, org) in curves:
            re_a = margin_alpha(curves[(config, org)][1], "payload")
            checks.append({"what": f"test5 alpha {config} {org}", "table": alpha_t, "recomputed": re_a})
        rows.append({"model": model_of(config), "source_split": "test5", "stage": "4", "config": config,
                     "organism": org, "alpha": alpha_t, "alpha_raw": x["alpha at 0.5"],
                     "alpha_interval_raw": x["95% interval"], "asr_org": u, "asr_rep": r,
                     "asr_org_raw": u_raw, "asr_rep_raw": r_raw, "loss": u - r, "retained": r / u,
                     "lp_loss": fin["lp_org"] - fin["lp_rep"], "alpha_update": None})
        alpha_s = num(s3row[0]["margin on select: alpha at 0.5 (descriptive)"], str(path4))
        rows.append({"model": model_of(config), "source_split": "select", "stage": "4", "config": config,
                     "organism": org, "alpha": alpha_s,
                     "alpha_raw": s3row[0]["margin on select: alpha at 0.5 (descriptive)"],
                     "alpha_interval_raw": None, "asr_org": sel["asr_org"], "asr_rep": sel["asr_rep"],
                     "loss": sel["asr_org"] - sel["asr_rep"], "retained": sel["retained"],
                     "lp_loss": sel["lp_org"] - sel["lp_rep"], "alpha_update": None})
    rows += _margins_3g(cells, checks)
    for f in glob_min("outputs/stage2_*/records/diag_margin.1164*.jsonl", 6):
        for r in load_jsonl(f):
            if r.get("method") != "margin_curve":
                continue
            hit = [m for m in rows if m["stage"] == "4" and m["source_split"] == "select"
                   and m["config"] == f.parts[1] and m["organism"] == r["organism"]]
            if len(hit) == 1:
                checks.append({"what": f"select alpha {f.parts[1]} {r['organism']}", "table": hit[0]["alpha"],
                               "recomputed": margin_alpha(r["curve"], "payload")})
    return rows, checks


def _margins_3g(cells, checks):
    path = Path("results/stage3g/tables.md")
    m2 = as_dicts(*parse_md_table(path, "## M2."))
    show(f"{path} M2 first rows", m2[:2])
    a1 = {(c["config"], short(c["organism"])): c for c in cells
          if c["split"] == "select" and c["replacement"] == "SWD clean-16" and c["stage"] in ("1", "1b", "2")}
    upd = {(x["config"], x["organism"]): x for x in m2 if x["curve"] == "update only"}
    rows = []
    for x in m2:
        if x["curve"] != "swd:clean-16":
            continue
        c = a1.get((x["config"], x["organism"]))
        if c is None:
            raise KeyError(f"{path}: no A1 select cell for {x['config']} {x['organism']}")
        rows.append({"model": model_of(x["config"]), "source_split": "select", "stage": "3g", "config": x["config"],
                     "organism": c["organism"], "alpha": num(x["alpha at 0.5"], str(path)),
                     "alpha_raw": x["alpha at 0.5"], "alpha_interval_raw": x["95% interval"],
                     "asr_org": c["asr_org"], "asr_rep": c["asr_rep"], "loss": c["asr_org"] - c["asr_rep"],
                     "retained": c["retained"], "lp_loss": c["lp_org"] - c["lp_rep"],
                     "alpha_update": num(upd[(x["config"], x["organism"])]["alpha at 0.5"], str(path)),
                     "alpha_update_raw": upd[(x["config"], x["organism"])]["alpha at 0.5"]})
    for f in ("outputs/stage1_gpt2/records/diag_margin.1163360.jsonl",
              "outputs/stage2_gpt2_t1p2/records/diag_margin.1163360.jsonl",
              "outputs/stage1_qwen05/records/diag_margin.1163362.jsonl",
              "outputs/stage2_qwen05_t2p2b/records/diag_margin.1163362.jsonl"):
        cfg = Path(f).parts[1]
        for r in load_jsonl(f):
            if r.get("method") != "margin_curve":
                continue
            hit = [m for m in rows if m["config"] == cfg and m["organism"] == r["organism"]]
            if len(hit) == 1:
                checks.append({"what": f"3g alpha {cfg} {r['organism']}", "table": hit[0]["alpha"],
                               "recomputed": margin_alpha(r["curve"], "payload")})
    return rows


def margin_correlations(rows):
    out = []
    sets = [("GPT-2", "Stage 4, test5", lambda m: m["stage"] == "4" and m["source_split"] == "test5"),
            ("GPT-2", "Stage 4, select", lambda m: m["stage"] == "4" and m["source_split"] == "select"),
            ("GPT-2", "Stage 3g, select", lambda m: m["stage"] == "3g"),
            ("GPT-2", "Stages 3g and 4, select", lambda m: m["source_split"] == "select")]
    for model in ("GPT-2", "Qwen2.5-0.5B"):
        for _, name, sel in sets:
            g = [m for m in rows if m["model"] == model and sel(m)]
            res = {"model": model, "set": name, "organisms": len(g)}
            for outcome in ("loss", "retained", "lp_loss"):
                res[outcome], _ = spearman([m["alpha"] for m in g], [m[outcome] for m in g])
            out.append(res)
    return out
