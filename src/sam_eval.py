"""
SAM 2.1 (automatic "segment everything" mode), scored exactly like the Hough baseline.
Needs a GPU (Colab: Runtime -> Change runtime type -> T4 GPU).

    python src/sam_eval.py --site apollo11 --preset default    # out-of-the-box SAM settings
    python src/sam_eval.py --site apollo11 --preset tuned      # settings chosen on Apollo 11
    python src/sam_eval.py --site apollo16 --preset tuned      # other sites: same frozen preset, no re-tuning

Outputs in results/<site>/: sam_<preset>_results.csv, sam_<preset>_settings.json,
sam_<preset>_vs_hough.png, sam_<preset>_overlays.png
"""

import argparse
import json
import time

import cv2
import numpy as np
import pandas as pd

from common import (MIN_R, MAX_R, circle_obj, draw_overlays, load_crops, load_labels, mask_obj,
                    pair_iou, plot_curves, result_row, score, site_dirs)

WEIGHTS = "sam2.1_b.pt"     # SAM 2.1 base; Ultralytics downloads it automatically

# Segment-everything settings as named presets, so every run is reproducible.
# Presets are fixed in code: they are chosen on Apollo 11 and reused unchanged on other sites.
#   points_stride:   one seed point every N px of SAM's 1024 input (smaller = denser grid)
#   conf_thres:      minimum predicted mask quality to keep
#   stability_thres: how stable a mask's outline must be to keep
PRESETS = {
    "default": dict(points_stride=32, conf_thres=0.88, stability_thres=0.95),  # Ultralytics/SAM defaults
    "tuned":   dict(points_stride=16, conf_thres=0.70, stability_thres=0.80),  # loosened for lunar images
}
POINTS_BATCH = 64           # seed points per GPU batch (lower if GPU runs out of memory)

# Post-processing (same for every preset and site)
TILES = 2                   # also run on a TILES x TILES grid of overlapping tiles (0 = full image only)
OVERLAP = 128               # tile overlap (px)
DEDUP_IOU = 0.7             # masks overlapping this much are treated as the same object
MIN_AREA = np.pi * MIN_R ** 2           # smallest labeled crater (12 m)
MAX_AREA = np.pi * (1.2 * MAX_R) ** 2   # bigger than the largest crater = background
MAX_ASPECT = 2.0            # drop long, thin masks (bbox long side / short side)


def sam_masks(predictor, rgb, cfg):
    """Automatic-mode masks at full image size. Calling the predictor directly (not model.predict)
    is what lets us pass the segment-everything settings."""
    r = predictor(source=rgb, points_stride=cfg["points_stride"], points_batch_size=POINTS_BATCH,
                  conf_thres=cfg["conf_thres"], stability_score_thresh=cfg["stability_thres"])[0]
    if r.masks is None:
        return []
    m = r.masks.data.cpu().numpy().astype(bool)
    h, w = rgb.shape[:2]
    if m.shape[1:] != (h, w):
        m = np.stack([cv2.resize(x.astype(np.uint8), (w, h),
                                 interpolation=cv2.INTER_NEAREST).astype(bool) for x in m])
    return list(m)


def keep(o):
    _, _, m = o
    area = m.sum()
    h, w = m.shape
    return MIN_AREA <= area <= MAX_AREA and max(h, w) / max(1, min(h, w)) <= MAX_ASPECT


def run_frame(predictor, gray, cfg):
    """SAM on the full image + overlapping tiles, then filter and de-duplicate."""
    rgb = np.stack([gray] * 3, axis=-1)
    objs = [mask_obj(m) for m in sam_masks(predictor, rgb, cfg)]
    if TILES > 1:
        size = gray.shape[0]
        tile = (size + OVERLAP * (TILES - 1)) // TILES
        starts = [int(round(i * (size - tile) / (TILES - 1))) for i in range(TILES)]
        for oy in starts:
            for ox in starts:
                for m in sam_masks(predictor, rgb[oy:oy + tile, ox:ox + tile], cfg):
                    o = mask_obj(m)
                    if o is not None:
                        objs.append((o[0] + ox, o[1] + oy, o[2]))
    objs = [o for o in objs if o is not None]
    n_raw = len(objs)
    objs = sorted([o for o in objs if keep(o)], key=lambda o: -o[2].sum())
    n_filt = len(objs)
    kept = []
    for o in objs:
        if all(pair_iou(o, k) < DEDUP_IOU for k in kept):
            kept.append(o)
    return kept, n_raw, n_filt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--preset", default="tuned", choices=PRESETS)
    args = ap.parse_args()
    cfg = PRESETS[args.preset]

    import torch
    from ultralytics.models.sam import SAM2Predictor
    if not torch.cuda.is_available():
        print("WARNING: no GPU detected - SAM will be extremely slow (hours). "
              "In Colab: Runtime -> Change runtime type -> T4 GPU.")

    _, results = site_dirs(args.site)
    crops = load_crops(args.site)
    labels = load_labels(args.site)
    shape = next(iter(crops.values())).shape
    gt = [circle_obj(x, y, r, shape) for x, y, r in labels[["x", "y", "r"]].values]
    print(f"{args.site}: {len(gt)} labeled craters, {len(crops)} frames, preset '{args.preset}' {cfg}")

    predictor = SAM2Predictor(overrides=dict(model=WEIGHTS, task="segment", mode="predict",
                                             imgsz=1024, save=False, verbose=False))
    rows, preds = [], {}
    for angle, gray in sorted(crops.items()):
        t0 = time.time()
        preds[angle], n_raw, n_filt = run_frame(predictor, gray, cfg)
        s = score(gt, preds[angle])
        rows.append(result_row(args.site, f"sam_{args.preset}", angle, s, len(gt))
                    | {"n_raw_masks": n_raw, "n_after_filters": n_filt})
        print(f"{angle:>6.2f} deg: {n_raw} raw -> {n_filt} filtered -> {s['n_pred']} kept | "
              f"recall {s['recall']:.3f}, mean IoU {s['mean_iou']:.3f}, precision {s['precision']:.3f} "
              f"({time.time() - t0:.0f}s)")

    tag = f"sam_{args.preset}"
    df = pd.DataFrame(rows)
    df.to_csv(results / f"{tag}_results.csv", index=False)
    json.dump({"weights": WEIGHTS, **cfg, "tiles": TILES, "overlap": OVERLAP, "dedup_iou": DEDUP_IOU,
               "min_area": float(MIN_AREA), "max_area": float(MAX_AREA), "max_aspect": MAX_ASPECT},
              open(results / f"{tag}_settings.json", "w"), indent=2)
    print(df.drop(columns=["site", "method"]).round(3).to_string(index=False))

    curves = {f"SAM 2.1 ({args.preset})": (df, "-o")}
    hough_csv = results / "hough_results.csv"
    if hough_csv.exists():
        curves["Hough"] = (pd.read_csv(hough_csv), "--s")
    plot_curves(curves, results / f"{tag}_vs_hough.png", f"{args.site}: SAM vs Hough")
    draw_overlays(crops, labels, preds, results / f"{tag}_overlays.png", "SAM",
                  dict(zip(df.incidence, df.recall)))
    print(f"Saved results to {results}")


if __name__ == "__main__":
    main()
