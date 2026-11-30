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
  4. Choose the combination: full-size crop possible first, then no very oblique frame (emission
     > 20 deg), then closest match to the Apollo 11 angles, then largest square, then closest to center.
     If nothing overlaps, print the shared area between every pair of options and stop.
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
from scipy.ndimage import binary_erosion, distance_transform_cdt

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


def square_sides(mask):
    """side[i, j] = side (cells) of the largest all-True square centered on cell (i, j).
    Chessboard distance to the nearest empty cell d gives a centered square of side 2d - 1."""
    padded = np.pad(mask, 1)                       # treat the grid edge as empty
    d = distance_transform_cdt(padded, metric="chessboard")[1:-1, 1:-1]
    return np.where(mask, 2 * d - 1, 0)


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
    match = {}                                     # Apollo 11 angles to match, if available
    ref_frames = ROOT / "data" / cfg.get("match_site", "apollo11") / "frames.csv"
    if ref_frames.exists():
        match = pd.read_csv(ref_frames).set_index("target_angle").incidence.to_dict()
    gi, gj = np.mgrid[0:gh, 0:gw]
    gx, gy = minx + (gj + 0.5) * GRID_M, maxy - (gi + 0.5) * GRID_M
    dist_grid = np.hypot(gx - cx[0], gy - cy[0])
    n_combos = int(np.prod([len(g) for g in groups]))
    print(f"\nSearching {n_combos} combinations")
    results = []
    for k, combo in enumerate(itertools.product(*groups), 1):
        pids = [p for c in combo for p in c["option"].split("+")]
        if len(pids) != len(set(pids)):            # same frame used for two angles
            continue
        inter = np.logical_and.reduce([masks[c["option"]] for c in combo])
        if inter.any():
            side = square_sides(inter)
            best_side = int(side.max())
            use = min(best_side, full_cells)
            ok = side >= use                       # every center where the usable square fits
            idx = np.argmin(np.where(ok, dist_grid, np.inf))
            i, j = np.unravel_index(idx, ok.shape)
            mismatch = sum(abs(c["incidence"] - match[a]) for a, c in zip(angles, combo) if a in match)
            results.append({"combo": combo, "side_m": best_side * GRID_M, "full": best_side >= full_cells,
                            "max_emission": max(c["emission"] for c in combo),
                            "mismatch": mismatch, "center": (gx[i, j], gy[i, j]),
                            "dist_km": dist_grid[i, j] / 1000})
        if k % 2000 == 0:
            print(f"  {k}/{n_combos} checked, {len(results)} with shared area")
    if not results:
        print("\nNo combination overlaps. Shared area between options of different angles (km^2):")
        opts = list(masks)
        for a, b in itertools.combinations(opts, 2):
            ov = np.logical_and(masks[a], masks[b]).sum() * GRID_M ** 2 / 1e6
            print(f"  {a:26s} {b:26s} {ov:7.2f}")
        raise SystemExit("Add frames that overlap the others to candidates.csv and rerun")

    # Rank: full-size crop first, then no very oblique frame (emission > 20 deg), then closest
    # match to the Apollo 11 angles, then the biggest square, then closest to the site center
    results.sort(key=lambda r: (not r["full"], r["max_emission"] > 20, round(r["mismatch"]),
                                -r["side_m"], r["dist_km"]))
    print("\nTop combinations:")
    for r in results[:8]:
        opts = " | ".join(c["option"] for c in r["combo"])
        print(f"  square {r['side_m']:>5.0f} m  angle mismatch {r['mismatch']:5.1f} deg  "
              f"max emission {r['max_emission']:5.2f} deg  {opts}")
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
