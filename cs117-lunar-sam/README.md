# Does sun angle change how well SAM finds lunar craters?

CS 117 (Computer Vision) final project, Team 15: Adhith Jacob, DeShawn Walker, Eshaan Punalekar.

**Question.** How does SAM 2.1's ability to find lunar craters change with solar incidence angle (≈11° to 82°),
how does it compare to a Hough circle baseline, and is the pattern the same on mare and highland terrain?

**Metric.** Recall at IoU ≥ 0.5 against circular crater annotations: the fraction of hand-labeled craters
(≥ 12 m diameter) matched one-to-one (Hungarian matching) by a prediction. Secondary: mean IoU and precision.
95% bootstrap confidence intervals over craters.

## Sites and splits

| Site | Terrain | Role | LROC photometric site |
|---|---|---|---|
| Apollo 11 | Mare | Tuning (validation) | NAC_PHO_E010N0230 |
| Apollo 16 | Highlands | Held-out test (run once, settings frozen) | NAC_PHO_E090S0155 |

Scope was reduced from three sites to two for time; Apollo 16 was kept over Apollo 17 because highlands vs.
mare gives the strongest terrain contrast for the research question.

Nothing is trained: SAM uses its released weights, and Hough has no learned weights. "Validation" means
hyperparameters were chosen on that site.

## Data

Images are LROC Narrow Angle Camera photometric products (ASU / NASA PDS), which LROC has already registered
to a terrain model, so the same map window lines up pixel-for-pixel across sun angles. For each site we cut one
1000 × 1000 px crop at 1 m/px from each of 6 frames spanning low to high sun. The frame IDs and exact incidence
angles are in `data/<site>/frames.csv`; raw `.IMG` files (1–5 GB each) are not stored here and are re-downloaded
by `prepare_frames.py`.

Craters were labeled by hand once per site on a mid-sun frame (rectangles fit to crater rims in
[makesense.ai](https://www.makesense.ai), converted to circles) and reused on every frame of that site.

## Results

Recall at IoU ≥ 0.5 [95% CI]. Incidence angle is measured from vertical, so a higher angle means a lower sun
and longer shadows.

**Apollo 11 (mare, tuning site), 154 craters ≥ 12 m**

| Method | 15.85° | 26.24° | 41.09° | 53.13° | 73.47° | 81.78° |
|---|---|---|---|---|---|---|
| Hough (baseline) | 0.16 [0.10–0.22] | 0.25 [0.18–0.32] | 0.21 [0.15–0.27] | 0.27 [0.21–0.34] | 0.24 [0.18–0.31] | 0.34 [0.27–0.42] |
| SAM 2.1, default settings | 0.01 [0.00–0.02] | 0.01 [0.00–0.03] | 0.01 [0.00–0.03] | 0.04 [0.01–0.08] | 0.05 [0.02–0.09] | 0.07 [0.03–0.12] |
| SAM 2.1, tuned | 0.24 [0.18–0.31] | 0.34 [0.27–0.42] | 0.25 [0.18–0.31] | 0.36 [0.29–0.43] | 0.37 [0.29–0.45] | 0.34 [0.27–0.42] |

**Apollo 16 (highlands, held-out test; Hough and SAM settings frozen from Apollo 11), 178 craters ≥ 12 m**

| Method | 11.26° | 28.92° | 41.79° | 54.23° | 71.44° | 79.72° |
|---|---|---|---|---|---|---|
| Hough (baseline) | 0.02 [0.01–0.04] | 0.07 [0.03–0.11] | 0.13 [0.08–0.19] | 0.25 [0.19–0.31] | 0.31 [0.25–0.38] | 0.40 [0.33–0.47] |
| SAM 2.1, tuned | 0.08 [0.04–0.12] | 0.13 [0.08–0.19] | 0.11 [0.07–0.16] | 0.11 [0.07–0.15] | 0.06 [0.03–0.10] | 0.12 [0.07–0.17] |

**Mean recall over the 6 sun angles**

| Method | Apollo 11 | Apollo 16 |
|---|---|---|
| Hough (baseline) | 0.25 | 0.20 |
| SAM 2.1, default settings | 0.03 | not run |
| SAM 2.1, tuned | 0.32 | 0.10 |

**What the results show**

- SAM's recall depends on terrain much more than on sun angle (0.32 on mare vs 0.10 on highlands).
  Within a site SAM is roughly flat across angles, and its confidence intervals overlap.
- On mare, tuned SAM matches or beats Hough at every angle, but the confidence intervals overlap.
- On highlands, Hough has higher recall than SAM above 50° (0.25–0.40 vs 0.06–0.12), but only by
  over-detecting: at 79.72° it makes 595 detections for 178 craters (12% precision).
- SAM at its default settings finds almost nothing on Apollo 11 (0.01–0.07), so the tuned settings matter.
- SAM often outlines only the dark shadow of large craters, or follows bright streaks and terrain edges,
  instead of crater rims (see `results/<site>/sam_tuned_overlays.png`).

Limits: one 1 km × 1 km crop per site, one set of hand labels per site, and SAM and Hough settings were
tuned on Apollo 11 only, so Apollo 11 numbers are the optimistic case and Apollo 16 is the held-out test.

Produced by:

```
python src/hough_baseline.py --site apollo11            -> results/apollo11/hough_results.csv
python src/hough_baseline.py --site apollo16 --params results/apollo11/hough_params_frozen.json
python src/sam_eval.py --site apollo11 --preset default -> results/apollo11/sam_default_results.csv
python src/sam_eval.py --site apollo11 --preset tuned   -> results/apollo11/sam_tuned_results.csv
python src/sam_eval.py --site apollo16 --preset tuned   -> results/apollo16/sam_tuned_results.csv
python src/compare_sites.py --sites apollo11 apollo16 --sam-preset tuned -> results/comparison/
```

## Status

Done: frames, labels, Hough baseline and SAM 2.1 evaluation on both sites, and the site comparison.
Remaining: final code cleanup and the highlight video.

## Repository layout

```
src/
  common.py            shared settings + scoring (every method is graded by this code)
  prepare_frames.py    download LROC frames, cut aligned crops
  convert_labels.py    makesense box export -> crater circles, overlay check
  find_common_crop.py  for sites whose frames have different footprints (Apollo 16): picks frames so all
                       six share the largest crop, then cuts aligned crops
  hough_baseline.py    Hough baseline (tunes on a site, or runs with frozen params)
  sam_eval.py          SAM 2.1 automatic mode, presets "default" and "tuned"
  compare_sites.py     main result: SAM vs Hough across sites and sun angles
data/<site>/
  site.json            LROC site ID, crop center, crop size
  frames.csv           target angle, LROC product ID, exact incidence angle
  frames_meta.csv      coverage and crop shift per frame (written by prepare_frames.py)
  crops/inc<angle>.png the 6 aligned crops
  labels_export.csv    raw makesense export
  labels.csv           crater circles (x, y, r) in pixels
results/<site>/        CSVs, frozen parameters, plots, overlays
results/comparison/    site comparison plot and tables (main result)
notebooks/             Colab notebook used to run the pipeline
```

## How to run (Google Colab)

```python
!git clone https://github.com/deshawnwalker/cs117-lunar-sam.git
%cd cs117-lunar-sam/cs117-lunar-sam
!pip install -q -r requirements.txt

# Only needed for a new site (downloads ~20 GB, keeps only the crops):
!python src/prepare_frames.py --site apollo11

!python src/convert_labels.py --site apollo11                 # after labeling in makesense.ai
!python src/hough_baseline.py --site apollo11                 # tunes + scores (~10-30 min)
!python src/sam_eval.py --site apollo11 --preset default      # needs a T4 GPU
!python src/sam_eval.py --site apollo11 --preset tuned

# Apollo 16 (held-out): same steps, frozen settings from Apollo 11
!python src/find_common_crop.py --site apollo16               # instead of prepare_frames.py
!python src/convert_labels.py --site apollo16
!python src/hough_baseline.py --site apollo16 --params results/apollo11/hough_params_frozen.json
!python src/sam_eval.py --site apollo16 --preset tuned

# Main result
!python src/compare_sites.py --sites apollo11 apollo16 --sam-preset tuned
```

## Design decisions

- **Size floor 12 m** (radius ≥ 6 px): smaller craters span too few pixels to label or detect reliably.
- **Crop shift:** the Apollo 11 crop is centered 100 m west of the landing site because one frame's image
  strip did not fully cover a crop centered on the site (90.7% valid). The shift is found automatically.
- **Normalization:** each crop is stretched between its 1st and 99th brightness percentile.
- **Hough** parameters are chosen by mean F1 across all sun angles of the tuning site, then frozen.
- **SAM 2.1 (`sam2.1_b.pt`) in segment-everything mode** with two fixed presets in `sam_eval.py`:
  `default` (point grid stride 32, confidence 0.88, stability 0.95) and `tuned` (stride 16, confidence 0.70,
  stability 0.80). The tuned preset was chosen on Apollo 11 and reused unchanged on Apollo 16. SAM also runs
  on a 2 × 2 grid of overlapping tiles, and masks are filtered by size and shape and de-duplicated
  (IoU 0.7) before scoring.
- Circle labels are an approximation, so results describe agreement with circular crater annotations,
  not exact segmentation quality.

## External resources

- OpenCV `HoughCircles`
- SAM 2.1 weights and automatic-mask code via the Ultralytics package
- LROC NAC photometric products, Arizona State University / NASA PDS: <https://data.lroc.im-ldi.com/lroc/rdr_product_select>
- Crater labels: our own, made in makesense.ai
