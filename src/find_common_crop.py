"""
Pick one frame per sun angle so that all six share the largest possible crop, then cut aligned crops.

    python src/find_common_crop.py --site apollo16

Use this instead of prepare_frames.py for sites where the frames are narrow strips with different
footprints (e.g. Apollo 16), so a fixed crop center is not covered by every frame.

Reads  data/<site>/site.json        lroc_site_id, center_lat/lon (tie-breaker only), crop_px (max size), res_m
       data/<site>/candidates.csv   target_angle, option, incidence, emission
                                    option is one product ID ("M126825870L") or a same-orbit L+R mosaic
                                    ("M126825870L+M126825870R"): the two NAC cameras image side-by-side
                                    strips at the same moment, so joining them widens coverage with
                                    identical lighting.
Writes data/<site>/frames.csv       chosen option per angle (same format prepare_frames.py writes)
       data/<site>/frames_meta.csv  coverage per frame
       data/<site>/crops/inc<target>.png
       data/<site>/site.json        updated with the chosen crop center and size

Steps
  1. Download every candidate frame (skips files already downloaded).
  2. Map each frame's valid (non-empty) pixels onto one coarse grid.
  3. For every combination of options (one per angle), intersect the valid areas and find the
     largest square inside the intersection.
  4. Choose the combination: full-size crop possible first, then lowest worst-case emission angle,
     then largest square, then closest to the site center.
  5. Verify the crop at full resolution (shrinking it if an edge pixel is empty), then crop,
     normalize and save exactly as prepare_frames.py does for Apollo 11.
"""

import argparse
import itertools
import json
import shutil
import subprocess

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_transform
from rasterio.warp import transform_bounds
from scipy.ndimage import binary_erosion

from common import ROOT, crop_path, site_dirs
from prepare_frames import MOON_LONLAT, find_img_url

GRID_M = 20        # coarse grid cell size (m) for the coverage search
SHRINK_PX = 50     # step when the full-resolution check finds empty edge pixels


def read_on_grid(src, ref_crs, transform, w, h, resampling):
    """Resample one frame onto a target grid. Returns image + empty-pixel mask."""
    with WarpedVRT(src, crs=ref_crs, transform=transform, width=w, height=h,
                   resampling=resampling) as vrt:
        img = vrt.read(1).astype(np.float32)
        bad = vrt.read_masks(1) == 0
    bad |= ~np.isfinite(img) | (img < -1e30)
    if src.nodata is not None:
        bad |= img == src.nodata
    return img, bad


def read_option(option, srcs, ref_crs, transform, w, h, resampling):
    """Read an option (single frame or L+R mosaic): first frame where valid, else the next."""
    img, bad = None, None
    for pid in option.split("+"):
        im, b = read_on_grid(srcs[pid], ref_crs, transform, w, h, resampling)
        if img is None:
            img, bad = im, b
        else:
            fill = bad & ~b
            img[fill] = im[fill]
            bad &= b
    return img, bad


def square_sizes(mask):
    """dp[i, j] = side (cells) of the largest all-True square whose bottom-right corner is cell (i, j)."""
    h, w = mask.shape
    dp = np.zeros((h + 1, w + 1), np.int32)
    for i in range(h):
        row, prev, cur = mask[i], dp[i], dp[i + 1]
        for j in range(w):
            if row[j]:
                cur[j + 1] = 1 + min(prev[j + 1], cur[j], prev[j])
    return dp[1:, 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--keep-raw", action="store_true", help="keep the downloaded .IMG files")
    args = ap.parse_args()

    data, _ = site_dirs(args.site)
    cfg = json.load(open(data / "site.json"))
    cands = pd.read_csv(data / "candidates.csv")
    raw_dir = ROOT / "raw" / args.site
    raw_dir.mkdir(parents=True, exist_ok=True)
    (data / "crops").mkdir(exist_ok=True)
    site_id, res, max_px = cfg["lroc_site_id"], cfg["res_m"], cfg["crop_px"]

    # 1. Download every frame named in any option
    pids = sorted({p for opt in cands.option for p in opt.split("+")})
    paths = {}
    for pid in pids:
        p = raw_dir / f"{site_id}_{pid}.IMG"
        paths[pid] = p
        if p.exists() and p.stat().st_size > 1e8:
            print(f"{pid}: already downloaded")
            continue
        url = find_img_url(site_id, pid)
        print(f"{pid}: downloading {url}")
        subprocess.run(["wget", "-c", "-q", "--show-progress", "-O", str(p), url], check=True)

    srcs = {pid: rasterio.open(p) for pid, p in paths.items()}
    ref_crs = srcs[pids[0]].crs
    for pid, s in srcs.items():
        print(f"{pid}: {s.res[0]:.2f} m/px, {s.width} x {s.height} px")

    # 2. Valid-pixel mask of every option on one coarse grid covering all frames
    bounds = np.array([transform_bounds(s.crs, ref_crs, *s.bounds) for s in srcs.values()])
    minx, miny = bounds[:, 0].min(), bounds[:, 1].min()
    maxx, maxy = bounds[:, 2].max(), bounds[:, 3].max()
    gw, gh = int(np.ceil((maxx - minx) / GRID_M)), int(np.ceil((maxy - miny) / GRID_M))
    grid = from_origin(minx, maxy, GRID_M, GRID_M)
    print(f"Coverage grid: {gw} x {gh} cells at {GRID_M} m (may take a few minutes per frame)")
    masks = {}
    for opt in cands.option.unique():
        _, bad = read_option(opt, srcs, ref_crs, grid, gw, gh, Resampling.nearest)
        masks[opt] = binary_erosion(~bad, iterations=1)   # 1-cell safety margin at strip edges
        print(f"  {opt}: {masks[opt].mean() * gw * gh * GRID_M ** 2 / 1e6:.1f} km^2 valid")

    # 3. Largest shared square for every combination (one option per angle)
    cx, cy = warp_transform(MOON_LONLAT, ref_crs, [cfg["center_lon"]], [cfg["center_lat"]])
    angles = sorted(cands.target_angle.unique())
    groups = [cands[cands.target_angle == a].to_dict("records") for a in angles]
    full_cells = int(np.ceil(max_px * res / GRID_M))
    results = []
    for combo in itertools.product(*groups):
        inter = np.logical_and.reduce([masks[c["option"]] for c in combo])
        dp = square_sizes(inter)
        side = int(dp.max())
        if side == 0:
            continue
        use = min(side, full_cells)
        # Among all squares of the usable size, take the one closest to the site center
        corners = np.argwhere(dp >= use)
        centers = [(minx + (j - use / 2 + 1) * GRID_M, maxy - (i - use / 2 + 1) * GRID_M)
                   for i, j in corners]
        dist = [np.hypot(x - cx[0], y - cy[0]) for x, y in centers]
        k = int(np.argmin(dist))
        results.append({"combo": combo, "side_m": side * GRID_M, "full": side >= full_cells,
                        "max_emission": max(c["emission"] for c in combo),
                        "center": centers[k], "dist_km": dist[k] / 1000})
    assert results, "No combination shares any common area - pick frames with overlapping footprints"

    results.sort(key=lambda r: (not r["full"], r["max_emission"], -r["side_m"], r["dist_km"]))
    print("\nTop combinations:")
    for r in results[:8]:
        opts = " | ".join(c["option"] for c in r["combo"])
        print(f"  square {r['side_m']:>5.0f} m  max emission {r['max_emission']:5.2f} deg  "
              f"{r['dist_km']:.2f} km from center  {opts}")
    best = results[0]

    # 4. Full-resolution check: shrink the crop until every frame covers it completely
    size = min(max_px, int(best["side_m"] / res))
    x0c, y0c = best["center"]
    while size > 0:
        half = size * res / 2
        t = from_origin(x0c - half, y0c + half, res, res)
        worst = min(100 * (1 - read_option(c["option"], srcs, ref_crs, t, size, size,
                                           Resampling.bilinear)[1].mean())
                    for c in best["combo"])
        print(f"crop {size} px -> lowest coverage {worst:.1f}%")
        if worst == 100.0:
            break
        size -= SHRINK_PX
    assert size > 0, "Full-resolution check failed at every size"

    # 5. Crop, normalize (1st-99th percentile stretch, as for Apollo 11), save
    rows, frames = [], []
    for a, c in zip(angles, best["combo"]):
        img, bad = read_option(c["option"], srcs, ref_crs, t, size, size, Resampling.bilinear)
        lo, hi = np.percentile(img[~bad], [1, 99])
        img8 = np.clip((img - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
        cv2.imwrite(str(crop_path(data, a)), img8)
        orig = max(srcs[p].res[0] for p in c["option"].split("+"))
        frames.append({"target_angle": a, "product_id": c["option"], "incidence": c["incidence"]})
        rows.append({"target_angle": a, "product_id": c["option"], "incidence": c["incidence"],
                     "emission": c["emission"], "orig_res_m": round(orig, 2),
                     "pct_valid": round(100 * (~bad).mean(), 1)})
    pd.DataFrame(frames).to_csv(data / "frames.csv", index=False)
    meta = pd.DataFrame(rows)
    meta.to_csv(data / "frames_meta.csv", index=False)

    lon, lat = warp_transform(ref_crs, MOON_LONLAT, [x0c], [y0c])
    cfg.update({"center_lat": round(lat[0], 5), "center_lon": round(lon[0], 5), "crop_px": size,
                "crop_note": "chosen by find_common_crop.py (largest square shared by all frames)"})
    json.dump(cfg, open(data / "site.json", "w"), indent=2)
    print("\n" + meta.to_string(index=False))
    print(f"\nCrop: {size} x {size} px at {res} m/px, centered at lat {lat[0]:.5f}, lon {lon[0]:.5f}")

    for s in srcs.values():
        s.close()
    if not args.keep_raw:
        shutil.rmtree(raw_dir)
        print(f"Deleted raw files in {raw_dir}")


if __name__ == "__main__":
    main()
