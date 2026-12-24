"""Rebuild the result tables and Figures 2-3 of the paper from results/ (CPU only).

Usage (from the repository root):
    python src/reproduce_results.py
Output: results/tables/*.csv and results/figures/*.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, TAB, FIG = ROOT / "results", ROOT / "results" / "tables", ROOT / "results" / "figures"
SYS = {"nllb": "NLLB-200", "mbart": "mBART-50", "mt5": "mT5-small", "moses": "Moses", "qwen": "Qwen3-8B"}
DIA = ["ark", "mtr", "mra", "ngp", "osg", "tng"]


def read(name):
    return pd.read_csv(RES / name)


def save(df, name, title):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / name, index=False)
    print(f"\n{title}\n{df.to_string(index=False)}")


def directions():
    """Per-direction direct, pivot, and copy scores (averaged over seeds)."""
    p = read("by_direction_pooled.csv")
    c = p[p.method == "copy"][["src", "tgt", "chrf", "bleu"]].rename(columns={"chrf": "copy_chrf", "bleu": "copy_bleu"})
    return read("delta_by_direction.csv").merge(c, on=["src", "tgt"])


def table3():
    f = pd.read_csv(ROOT / "configs" / "fold_assignment.csv")
    g = f.groupby("dialect")
    t = pd.DataFrame({"videos": g.video_id.nunique(), "speakers": g.speaker_id.nunique(),
                      "groups": g.group.nunique(), "utterances": g.size()})
    t = t.join(f.pivot_table(index="dialect", columns="fold", values="utt_id", aggfunc="count").add_prefix("fold_"))
    t.loc["total"] = t.sum()
    save(t.reset_index(), "table3_corpus.csv", "TABLE III. Corpus")


def table6(d):
    m = read("macro_seed_summary.csv").set_index(["method", "mode"])
    tests = {k: read(f"paired_tests_macro_{k}.csv").query("is_primary_row").set_index("method") for k in ("chrf", "bleu")}
    rows = []
    for s, name in SYS.items():
        row = {"system": name}
        for k in ("chrf", "bleu"):
            for mode in ("direct", "pivot"):
                v = m.loc[(s, mode)]
                sd = "" if pd.isna(v[f"{k}_sd"]) else f" ± {v[f'{k}_sd']:.2f}"
                row[f"{mode}_{k}"] = f"{v[f'{k}_mean']:.2f}{sd}"
            t = tests[k].loc[s]
            row[f"delta_{k}"] = f"{t.delta_direct_minus_pivot:.2f} [{t.ci95_low:.2f}, {t.ci95_high:.2f}]"
        x = d[d.method == s]
        row["direct/pivot_above_copy"] = f"{(x.chrf_direct > x.copy_chrf).sum()} / {(x.chrf_pivot > x.copy_chrf).sum()}"
        rows.append(row)
    save(pd.DataFrame(rows), "table6_macro.csv", "TABLE VI. Macro-averaged scores")


def table7(d):
    f = read("macro_by_fold.csv").groupby(["method", "mode", "rotation"]).chrf.mean().unstack()
    s = read("sensitivity_delta_summary.csv").set_index(["variant", "method"]).chrf_delta
    rows = []
    for k, name in SYS.items():
        r = {"system": name, "all": s["all", k]}
        r.update({f"fold_{i}": f.loc[(k, "direct"), i] - f.loc[(k, "pivot"), i] for i in (1, 2, 3)})
        r["no_repeats"] = s["clean_strict", k]
        r["no_tengger"] = d[(d.method == k) & (d.src != "tng") & (d.tgt != "tng")].chrf_delta.mean()
        rows.append(r)
    save(pd.DataFrame(rows).round(2), "table7_sensitivity.csv", "TABLE VII. Folds and sensitivity checks")


def table8():
    h, a = read("human_eval_means.csv"), read("human_eval_agreement.csv")
    dims = ["adequacy_1_5", "fluency_1_5", "dialect_fidelity_1_5"]
    t = h.pivot(index="tgt", columns="mode", values=dims)
    t.columns = [f"{x}_{y}" for x, y in t.columns]
    t = t.join(a.pivot(index="tgt", columns="dimensi", values="kappa_quadratic").add_prefix("kappa_"))
    lw = read("localword_summary.csv").pivot(index="tgt", columns="mode", values=["prop_makna_tersampaikan", "prop_retensi_bentuk_sama"])
    lw.columns = [f"{x}_{y}" for x, y in lw.columns]
    save(t.join(lw).round(3).reset_index(), "table8_native_speaker.csv", "TABLE VIII. Native-speaker judgments")
    save(read("human_eval_tests.csv"), "table8_rating_tests.csv", "Tests of the ratings")
    save(read("h3_uji_kata_lokal.csv"), "table8_h3_tests.csv", "Tests of H3")


def table9():
    a = read("h2_mantel.csv")[["method", "proximity", "r", "p_exact"]]
    b = read("h2_copy_chrf.csv").rename(columns={"spearman_r": "r"})[["method", "proximity", "r", "p_exact"]]
    t = pd.concat([a, b])
    t["cell"] = t.apply(lambda x: f"{x.r:.2f} ({x.p_exact:.4f})", axis=1)
    t = t.pivot(index="method", columns="proximity", values="cell").loc[list(SYS)].rename(index=SYS)
    save(t.reset_index(), "table9_closeness.csv", "TABLE IX. Spearman rho (exact p)")


def figure2(d):
    fig, ax = plt.subplots(figsize=(7, 2.8))
    rng = np.random.default_rng(0)
    for i, (s, name) in enumerate(SYS.items()):
        for off, col, c in ((-0.18, "chrf_direct", "#1f6fb2"), (0.18, "chrf_pivot", "#d9682b")):
            y = d[d.method == s][col] - d[d.method == s].copy_chrf
            ax.scatter(i + off + rng.uniform(-0.09, 0.09, len(y)), y, s=8, color=c, alpha=0.7,
                       label=col.split("_")[1].title() if i == 0 else None)
            ax.hlines(y.mean(), i + off - 0.13, i + off + 0.13, color="k", lw=1.6)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(SYS)), SYS.values())
    ax.set_ylabel("chrF minus copy chrF")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "figure2_vs_copy.png", dpi=300)


def figure3(d):
    fig, axes = plt.subplots(2, 3, figsize=(8, 5))
    copy = d[d.method == "nllb"].pivot(index="src", columns="tgt", values="copy_chrf")
    panels = [("Copy baseline, chrF", copy, "Greys", 35, 90)]
    panels += [(f"{n}, Δ chrF", d[d.method == s].pivot(index="src", columns="tgt", values="chrf_delta"), "Blues", 0, 33)
               for s, n in SYS.items()]
    for ax, (title, m, cmap, lo, hi) in zip(axes.flat, panels):
        a = m.reindex(index=DIA, columns=DIA).values
        ax.imshow(a, cmap=cmap, vmin=lo, vmax=hi)
        for i in range(6):
            for j in range(6):
                if not np.isnan(a[i, j]):
                    ax.text(j, i, f"{a[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                            color="white" if (a[i, j] - lo) / (hi - lo) > 0.6 else "black")
        ax.set_xticks(range(6), [x.title() for x in DIA], fontsize=7)
        ax.set_yticks(range(6), [x.title() for x in DIA], fontsize=7)
        ax.set_title(title, fontsize=8)
    fig.supxlabel("Target", fontsize=8)
    fig.supylabel("Source", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "figure3_directions.png", dpi=300)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    d = directions()
    table3(); table6(d); table7(d); table8(); table9(); figure2(d); figure3(d)
    print(f"\nTables: {TAB}\nFigures: {FIG}")
