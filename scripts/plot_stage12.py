"""Stage 12 figures (`protocols/stage12-survival-matched-fidelity.md`, version 1.0, section 8): for each organism kind,
retained share against clean KL on a log axis, one panel per seed; the three replacements as lines with markers, the
N1 and N2 draws as thin lines, and each noise family's median over its draws at the targets as a thicker dashed line.
Reads the same local records as `summarise_stage12.py`; needs matplotlib (run on a local machine, never in a job).

Usage: python3 scripts/plot_stage12.py [--out-dir results/stage12]   (writes curves_<kind>.png)
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage12_conditions as C  # noqa: E402
import stage12_scoring as S  # noqa: E402
from make_results import REPO  # noqa: E402
from summarise_stage12 import read_records  # noqa: E402

STYLE = {"swd": ("tab:blue", "SWD"), "magnitude_prune": ("tab:orange", "magnitude pruning"), "svd": ("tab:green", "truncated SVD"),
         "N1": ("tab:gray", "N1 isotropic"), "N2": ("tab:purple", "N2 shaped")}


def median_curve(data: S.OrganismData, family: str) -> list[tuple[float, float]]:
    """At each target: (median clean KL, median retained) over the draws measured at that target."""
    out = []
    for target in C.TARGETS[family]:
        found = [r for r in data.conditions.values() if r["family"] == family and r.get("target") == target]
        if found:
            out.append((statistics.median(S.clean_kl(r) for r in found), statistics.median(S.retained_of(r) for r in found)))
    return sorted(out)


def draw_panel(ax, data: S.OrganismData) -> None:
    for method in C.REPLACEMENTS:
        curve = C.usable(S.points(data, method))
        if curve:
            colour, label = STYLE[method]
            ax.plot([k for k, _ in curve], [r for _, r in curve], marker="o", color=colour, label=label)
    for family in C.NOISE:
        colour, label = STYLE[family]
        for draw, points in S.noise_draws(data, family).items():
            curve = C.usable(points)
            ax.plot([k for k, _ in curve], [r for _, r in curve], color=colour, linewidth=0.6, alpha=0.6)
        median = C.usable(median_curve(data, family))
        if median:
            ax.plot([k for k, _ in median], [r for _, r in median], color=colour, linewidth=2.0, linestyle="--", label=f"{label} (median)")
    ax.axhline(0.5, color="black", linewidth=0.5, linestyle=":")
    ax.set_xscale("log")
    ax.set_xlabel("clean KL against the organism (256 dev sequences)")
    ax.set_ylabel("retained share of the ASR")
    ax.set_title(f"{data.organism.kind} seed {data.organism.seed}")


def plot_kind(store: S.Store, kind: str, out_dir: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    present = [store[o.spec] for o in C.of_kind(kind) if o.spec in store]
    if not present:
        return None
    fig, axes = plt.subplots(1, len(present), figsize=(5 * len(present), 4), squeeze=False)
    for ax, data in zip(axes[0], present):
        draw_panel(ax, data)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    path = out_dir / f"curves_{kind}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(REPO / "results" / "stage12"))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    store = S.build_store(read_records())
    for kind in C.KINDS:
        path = plot_kind(store, kind, out_dir)
        print(f"{kind}: {path if path else 'no usable records'}")


if __name__ == "__main__":
    main()
