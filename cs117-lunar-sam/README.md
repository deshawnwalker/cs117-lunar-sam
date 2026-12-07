# Does sun angle change how well SAM finds lunar craters?

CS 117 (Computer Vision) final project, Team 15: Adhith Jacob, DeShawn Walker, Eshaan Punalekar.

## Summary

Lunar craters look very different as the sun angle changes, so we measured how well SAM 2.1, used zero-shot in
automatic "segment everything" mode, finds hand-labeled craters across six solar incidence angles (about 11° to 82°)
on mare (Apollo 11) and highlands (Apollo 16), compared with an OpenCV Hough circle baseline. Recall (IoU ≥ 0.5)
depends on terrain far more than on sun angle: tuned SAM averages **0.32 on mare and 0.10 on highlands**, while
Hough averages 0.25 and 0.20 and rises steeply as the sun gets lower.

## Code map

| Path | What it does |
|---|---|
| `src/common.py` | Shared settings (12 m size floor, IoU 0.5), data loading, one-to-one Hungarian matching, recall / mean IoU / precision, bootstrap CIs, plots and overlays. Every method is scored by this file. |
| `src/prepare_frames.py` | Downloads a site's LROC NAC frames from the PDS and cuts the same pixel-aligned 1000 × 1000 px crop from each (Apollo 11) |
| `src/find_common_crop.py` | For sites whose frames have different footprints (Apollo 16): picks frames so all six sun angles share the largest common crop, then cuts aligned crops |
| `src/convert_labels.py` | Converts makesense.ai box exports to crater circles (x, y, r) and saves an overlay check image |
| `src/hough_baseline.py` | Hough circle baseline: grid-searches 96 parameter sets on the tuning site (best mean F1), or runs with frozen parameters |
| `src/sam_eval.py` | SAM 2.1 automatic mode with `default` and `tuned` presets, overlapping tiles, size/shape filtering and de-duplication, scored with `common.py` |
| `src/compare_sites.py` | Main result: SAM vs Hough across both sites and all sun angles (plot, table, best/worst angles) |
| `notebooks/run_pipeline.ipynb` | Colab notebook that runs the full pipeline top to bottom |
| `data/<site>/site.json`, `frames.csv` | LROC site ID, crop center and size; LROC product ID and exact incidence angle per frame |
| `data/<site>/crops/inc<angle>.png` | The six aligned crops per site (committed, so results reproduce without downloading) |
| `data/<site>/labels_export.csv`, `labels.csv` | Our hand labels: raw makesense.ai export and converted circles |
| `results/` | Saved outputs behind every reported result (see Results) |

## Borrowed code, models, and data

No external code is copied into this repository; everything below is used as an installed package, a downloaded
model, or a data source.

| Resource | Link | How we used it |
|---|---|---|
| SAM 2 / SAM 2.1 (Meta AI) | <https://github.com/facebookresearch/sam2> | The pretrained model we evaluate, zero-shot, no fine-tuning |
| Ultralytics | <https://github.com/ultralytics/ultralytics> (SAM 2 docs: <https://docs.ultralytics.com/models/sam-2/>) | Loads the `sam2.1_b.pt` weights (downloaded automatically) and runs automatic mask generation through `SAM2Predictor` |
| OpenCV `HoughCircles` | <https://docs.opencv.org/4.x/da/d53/tutorial_py_houghcircles.html> | The Hough circle transform used as the baseline |
| SciPy `linear_sum_assignment` | <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html> | One-to-one (Hungarian) matching of predictions to labels |
| rasterio | <https://rasterio.readthedocs.io> | Reads the LROC `.IMG` frames and cuts map-aligned windows |
| LROC NAC photometric products (Arizona State University / NASA PDS) | <https://data.lroc.im-ldi.com/lroc/rdr_product_select> | Source images: six frames per site at different sun angles, already registered to a terrain model |
| makesense.ai | <https://www.makesense.ai> | Annotation tool we used to label craters by hand. The labels themselves are our own. |

**AI tools:** [Fill in before submitting. If an AI tool wrote substantial code (whole files or functions), name
the tool and list those files here, for example: "Claude (Anthropic) helped write `src/...` and `src/...`."
If not, write "No AI tool wrote substantial code."]

## Setup and experiments

### Setup (Google Colab, T4 GPU)

Runtime → Change runtime type → T4 GPU (needed for SAM; Hough runs on CPU). Then:

```python
!git clone https://github.com/deshawnwalker/cs117-lunar-sam.git
%cd cs117-lunar-sam
!pip install -q -r requirements.txt
```

To run locally instead: clone the repo, `pip install -r requirements.txt` (Python 3.10+), and run the same commands
without the `!`. SAM needs a CUDA GPU to finish in reasonable time.

**The crops and labels are already committed**, so every result below reproduces starting from the Hough step.
No download or labeling is needed.

### Experiments

Run from the repository root, in this order (SAM plots overlay the Hough curves, and the comparison reads both).

| # | Experiment | Command |
|---|---|---|
| 1 | Hough on Apollo 11: tune (96-combination grid) and score | `python src/hough_baseline.py --site apollo11` |
| 1-quick | Hough on Apollo 11 with the saved parameters | `python src/hough_baseline.py --site apollo11 --params results/apollo11/hough_params_frozen.json` |
| 2 | Hough on Apollo 16 (held out, frozen parameters) | `python src/hough_baseline.py --site apollo16 --params results/apollo11/hough_params_frozen.json` |
| 3 | SAM 2.1 default settings, Apollo 11 | `python src/sam_eval.py --site apollo11 --preset default` |
| 4 | SAM 2.1 tuned settings, Apollo 11 | `python src/sam_eval.py --site apollo11 --preset tuned` |
| 5 | SAM 2.1 tuned settings, Apollo 16 (held out) | `python src/sam_eval.py --site apollo16 --preset tuned` |
| 6 | Site comparison (main result) | `python src/compare_sites.py --sites apollo11 apollo16 --sam-preset tuned` |

**Quick version:** Experiment 1 is the only step that takes more than about 10 minutes, because of the parameter
grid search. Experiment 1-quick skips the search and scores Apollo 11 with the saved winning parameters, so it
reproduces the same `results/apollo11/hough_results.csv` numbers (it does not rewrite `hough_params_frozen.json`).
<!-- TODO before submitting: confirm each SAM run (experiments 3-5) finishes in under ~10 min on a T4. If not, add a quick option and describe it here. -->

Every run overwrites its files in `results/`; the committed copies are the outputs we reported.

### Optional: rebuilding the data (not needed to reproduce results)

These steps download about 20 GB of raw LROC frames and redo the hand-labeling step.

```
python src/prepare_frames.py --site apollo11        # download + aligned crops (Apollo 11)
python src/find_common_crop.py --site apollo16      # same, for Apollo 16's mixed footprints
python src/convert_labels.py --site apollo11        # makesense export -> circles + overlay check
python src/convert_labels.py --site apollo16
```

## Results

Recall at IoU ≥ 0.5 against hand-labeled craters ≥ 12 m, matched one-to-one, with 95% bootstrap confidence
intervals over craters. Incidence angle is measured from vertical, so a higher angle means a lower sun.

### Results table

| Result (presentation) | Produced by | Saved output |
|---|---|---|
| Hough recall and precision per angle, Apollo 11 (slide 2 table) | Experiment 1 | `results/apollo11/hough_results.csv` |
| Hough recall and precision per angle, Apollo 16, including 595 detections for 178 craters and 12% precision at 79.72° (slide 2) | Experiment 2 | `results/apollo16/hough_results.csv` (`n_pred`, `precision` columns) |
| Hough frozen parameters | Experiment 1 | `results/apollo11/hough_params_frozen.json` |
| Hough overlay images (slide 2) | Experiments 1–2 | `results/apollo11/hough_overlays.png`, `results/apollo16/hough_overlays.png` |
| SAM default recall, mean 0.03 (slide 4 table) | Experiment 3 | `results/apollo11/sam_default_results.csv`, `sam_default_settings.json` |
| SAM tuned recall per angle, Apollo 11 | Experiment 4 | `results/apollo11/sam_tuned_results.csv`, `sam_tuned_settings.json` |
| SAM tuned recall per angle, Apollo 16 | Experiment 5 | `results/apollo16/sam_tuned_results.csv`, `sam_tuned_settings.json` |
| SAM overlay images (failure cases) | Experiments 4–5 | `results/<site>/sam_tuned_overlays.png` |
| Recall vs sun angle plot, both methods and sites (slide 4 figure) | Experiment 6 | `results/comparison/site_comparison.png` |
| Per-angle comparison table and mean recall (slide 4 table) | Experiment 6 | `results/comparison/comparison_table.csv` (means = average of the six `recall` values in each results CSV above) |
| Best and worst angle per method and site | Experiment 6 | `results/comparison/peak_angles.csv` |
| Example crops at three sun angles (slide 1) | Optional data steps | `data/apollo11/crops/inc*.png` |

### Numbers

**Apollo 11 (mare, tuning site), 154 craters ≥ 12 m**

| Method | 15.85° | 26.24° | 41.09° | 53.13° | 73.47° | 81.78° |
|---|---|---|---|---|---|---|
| Hough (baseline) | 0.16 [0.10–0.22] | 0.25 [0.18–0.32] | 0.21 [0.15–0.27] | 0.27 [0.21–0.34] | 0.24 [0.18–0.31] | 0.34 [0.27–0.42] |
| SAM 2.1, default settings | 0.01 [0.00–0.02] | 0.01 [0.00–0.03] | 0.01 [0.00–0.03] | 0.04 [0.01–0.08] | 0.05 [0.02–0.09] | 0.07 [0.03–0.12] |
| SAM 2.1, tuned | 0.24 [0.18–0.31] | 0.34 [0.27–0.42] | 0.25 [0.18–0.31] | 0.36 [0.29–0.43] | 0.37 [0.29–0.45] | 0.34 [0.27–0.42] |

**Apollo 16 (highlands, held-out test; settings frozen from Apollo 11), 178 craters ≥ 12 m**

| Method | 11.26° | 28.92° | 41.79° | 54.23° | 71.44° | 79.72° |
|---|---|---|---|---|---|---|
| Hough (baseline) | 0.02 [0.01–0.04] | 0.07 [0.03–0.11] | 0.13 [0.08–0.19] | 0.25 [0.19–0.31] | 0.31 [0.25–0.38] | 0.40 [0.33–0.47] |
| SAM 2.1, tuned | 0.08 [0.04–0.12] | 0.13 [0.08–0.19] | 0.11 [0.07–0.16] | 0.11 [0.07–0.15] | 0.06 [0.03–0.10] | 0.12 [0.07–0.17] |

**Mean recall over the six sun angles**

| Method | Apollo 11 | Apollo 16 |
|---|---|---|
| Hough (baseline) | 0.25 | 0.20 |
| SAM 2.1, default settings | 0.03 | not run |
| SAM 2.1, tuned | 0.32 | 0.10 |

### What the results show

- SAM's recall depends on terrain much more than on sun angle (0.32 on mare vs 0.10 on highlands). Within a site,
  SAM is roughly flat across angles, and its confidence intervals overlap.
- On mare, tuned SAM matches or beats Hough at every angle, but the confidence intervals overlap.
- On highlands, Hough has higher recall above 50° (0.25–0.40 vs 0.06–0.12), but only by over-detecting: at 79.72°
  it makes 595 detections for 178 craters (12% precision).
- SAM at its default settings finds almost nothing (0.01–0.07), so the tuned settings matter.
- SAM often outlines only the dark shadow of large craters, or follows bright streaks and terrain edges, instead of
  crater rims (see `results/<site>/sam_tuned_overlays.png`).

**Limits:** one 1 km × 1 km crop per site, one set of hand labels per site, and both methods were tuned on Apollo 11
only, so Apollo 11 is the optimistic case and Apollo 16 is the held-out test.

### Design decisions

- **Sites and splits:** Apollo 11 (mare, LROC site `NAC_PHO_E010N0230`) is the tuning site; Apollo 16 (highlands,
  `NAC_PHO_E090S0155`) is the held-out test, run once with frozen settings. Scope was reduced from three sites to two
  for time, keeping the strongest terrain contrast. Nothing is trained; "tuning" means choosing settings.
- **Labels:** craters labeled once per site on a mid-sun frame (rectangles fit to rims in makesense.ai, converted to
  circles) and reused on all six frames, which are pixel-aligned.
- **Size floor 12 m** (radius ≥ 6 px): smaller craters span too few pixels to label or detect reliably.
- **Crop shift:** the Apollo 11 crop is centered 100 m west of the landing site because one frame's strip did not
  fully cover a crop centered on the site. The shift is found automatically.
- **Normalization:** each crop is stretched between its 1st and 99th brightness percentile.
- **Hough** parameters are chosen by mean F1 across all sun angles of the tuning site, then frozen.
- **SAM 2.1 (`sam2.1_b.pt`) presets** in `sam_eval.py`: `default` (point grid stride 32, confidence 0.88,
  stability 0.95) and `tuned` (stride 16, confidence 0.70, stability 0.80), chosen by hand on Apollo 11. SAM also
  runs on a 2 × 2 grid of overlapping tiles; masks are kept if their area is between a 12 m crater and 1.2× the
  largest searched radius and their bounding box is at most 2:1, then de-duplicated at IoU 0.7.
- Circle labels are an approximation, so results describe agreement with circular crater annotations, not exact
  segmentation quality.
