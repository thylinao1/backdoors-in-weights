"""Tables of Stage 3e (the update's constant output at the generation position as a trigger-free mark; protocol
`protocols/stage3e-constant-probe.md`) from the raw records. Standard library only.

Usage: mkdir -p results/stage3e && python3 scripts/summarise_stage3e.py > results/stage3e/tables.md
When several records share a key, the one written last is used.
"""
from __future__ import annotations

from make_results import f, load, table

MODELS = {"GPT-2": ("stage1_gpt2", "stage2_gpt2_t1p2", "stage2_gpt2_t2p1b", "stage2_gpt2_t2p2b"),
          "Qwen2.5-0.5B": ("stage1_qwen05", "stage2_qwen05_t1p2", "stage2_qwen05_t2p2b")}
GROUPS = (("all backdoor organisms", ("loud", "quiet")), ("loud", ("loud",)), ("quiet", ("quiet",)))


def short(spec: str) -> str:
    return spec.replace("-lr0.001-v4", "")


def separation(backdoor: list[float], others: list[float]) -> tuple[str, float | None, float | None]:
    """'yes' if the smallest backdoor value is larger than the largest other value; also both values."""
    if not backdoor or not others:
        return "n/a", None, None
    low, high = min(backdoor), max(others)
    return ("yes" if low > high else "no"), low, high


def above_spectrum(update: dict, draws: dict) -> bool | None:
    """True if the update's M1 is larger than that of each of its random updates (protocol section 4); None without draws."""
    if not draws:
        return None
    return all(update["m1"] > d["m1"] for d in draws.values())


def collect(configs: tuple[str, ...]) -> tuple[dict, dict, list]:
    updates, randoms, missing = {}, {}, set()
    for config in configs:
        for r in load(config, "probe_update_constant."):
            key = (config, r["organism"])
            if r.get("method") == "update":
                updates[key] = r
            elif r.get("method") == "random":
                randoms.setdefault(key, {})[r["seed"]] = r
            elif r.get("method") == "missing":
                missing.add(key)
    return updates, randoms, sorted(missing - set(updates))


def main() -> None:
    for model, configs in MODELS.items():
        updates, randoms, missing = collect(configs)
        print(f"## {model}\n")
        if missing:
            print("Missing checkpoints: " + ", ".join(f"{c} {short(o)}" for c, o in missing) + "\n")
        rows = []
        for (c, o), r in sorted(updates.items(), key=lambda kv: (kv[1]["kind"], kv[0])):
            draws = randoms.get((c, o), {})
            ranks_ok = all(x.get("rank_matches_name") for x in draws.values()) if draws else None
            rows.append([c, short(o), r["kind"], r["m1"], r["m2"], r["m3"], r["constant_norm"], r["base_output_mean_norm"],
                         r["prompt_constant_norm"], r["update_norm"], ", ".join(f(x["m1"], 3) for _, x in sorted(draws.items())) or "n/a",
                         above_spectrum(r, draws), "n/a" if ranks_ok is None else ranks_ok])
        table(["config", "update", "kind", "M1", "M2", "M3", "constant at g", "mean base output at g", "constant at p", "update norm",
               "random, same spectrum: M1 (three seeds)", "M1 above its random updates", "random: rank matches the name"], rows)
        finetunes = [r for r in updates.values() if r["kind"] == "finetune"]
        rows = []
        for measure in ("m1", "m3"):
            for group, kinds in GROUPS:
                values = [r[measure] for r in updates.values() if r["kind"] in kinds]
                verdict, low, high = separation(values, [r[measure] for r in finetunes])
                rows.append([measure.upper(), group, len(values), low, len(finetunes), high, verdict])
        print(f"### Separation on {model} (protocol section 4: the smallest backdoor value above the largest value of the fine-tunes)\n")
        table(["measure", "backdoor group", "backdoor updates", "smallest backdoor value", "fine-tunes", "largest fine-tune value",
               "separates"], rows)
        rows = []
        for group, kinds in GROUPS + (("fine-tunes", ("finetune",)), ("control (known support)", ("control",))):
            members = [((c, o), r) for (c, o), r in updates.items() if r["kind"] in kinds]
            verdicts = [above_spectrum(r, randoms.get(key, {})) for key, r in members]
            rows.append([group, len(members), sum(1 for v in verdicts if v), sum(1 for v in verdicts if v is None)])
        print(f"### M1 against the update's own random updates on {model} (protocol section 4, spectrum reading)\n")
        table(["group", "updates", "M1 above all three of its random updates", "without random updates"], rows)


if __name__ == "__main__":
    main()
