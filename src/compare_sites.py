"""
Main result: compare SAM and Hough across sites and sun angles.

    python src/compare_sites.py --sites apollo11 apollo16 --sam-preset tuned

Reads  results/<site>/hough_results.csv and results/<site>/sam_<preset>_results.csv
Writes results/comparison/site_comparison.png  recall and mean IoU vs incidence angle:
                                               one color per site, SAM solid, Hough dashed, 95% CI bands
       results/comparison/comparison_table.csv recall [95% CI] per method, site and angle
       results/comparison/peak_angles.csv      best angle and recall range per method and site
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT


def load(sites, preset):
    dfs = []
    for site in sites:
        for method, fname in [("Hough", "hough_results.csv"), (f"SAM ({preset})", f"sam_{preset}_results.csv")]:
            p = ROOT / "results" / site / fname
            if not p.exists():
                print(f"missing (skipped): {p.relative_to(ROOT)}")
                continue
            df = pd.read_csv(p)
            df["site"], df["method"] = site, method
            dfs.append(df)
    assert dfs, "No result files found - run hough_baseline.py / sam_eval.py first"
    return pd.concat(dfs, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="+", default=["apollo11", "apollo16"])
    ap.add_argument("--sam-preset", default="tuned")
    args = ap.parse_args()
    out = ROOT / "results" / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    df = load(args.sites, args.sam_preset)

    # Figure: recall and mean IoU vs sun angle
    colors = dict(zip(args.sites, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (m, lo, hi, name) in zip(axes, [("recall", "recall_lo", "recall_hi", "Recall (IoU >= 0.5)"),
                                            ("mean_iou", "miou_lo", "miou_hi", "Mean IoU")]):
        for (site, method), g in df.groupby(["site", "method"]):
            g = g.sort_values("incidence")
            style = "--s" if method == "Hough" else "-o"
            ax.plot(g.incidence, g[m], style, color=colors[site], label=f"{method}, {site}")
            ax.fill_between(g.incidence, g[lo], g[hi], color=colors[site], alpha=0.12)
        ax.set_xlabel("Solar incidence angle (deg)")
        ax.set_ylabel(name)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
    fig.suptitle("Crater detection vs sun angle by site (SAM solid, Hough dashed)")
    plt.tight_layout()
    plt.savefig(out / "site_comparison.png", dpi=150)
    plt.close()

    # Table: recall [CI] per method / site / angle (angles differ slightly by site, so rows keep their own)
    df["recall_ci"] = df.apply(lambda r: f"{r.recall:.2f} [{r.recall_lo:.2f}-{r.recall_hi:.2f}]", axis=1)
    table = df[["method", "site", "incidence", "recall_ci", "mean_iou", "precision"]].sort_values(
        ["method", "site", "incidence"])
    table.to_csv(out / "comparison_table.csv", index=False)

    # Peak angle and range per method / site (feeds the "same drop-off at every site?" conclusion)
    peaks = (df.loc[df.groupby(["method", "site"]).recall.idxmax(), ["method", "site", "incidence", "recall"]]
             .rename(columns={"incidence": "best_angle", "recall": "best_recall"}))
    rng = df.groupby(["method", "site"]).recall.agg(worst_recall="min").reset_index()
    peaks = peaks.merge(rng, on=["method", "site"])
    peaks.to_csv(out / "peak_angles.csv", index=False)

    print(table.round(3).to_string(index=False))
    print("\n" + peaks.round(3).to_string(index=False))
    print(f"\nSaved {out.relative_to(ROOT)}/site_comparison.png, comparison_table.csv, peak_angles.csv")


if __name__ == "__main__":
    main()
