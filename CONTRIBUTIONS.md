# Contributions

Written by the team together.

**Note on the commit history:** we developed and ran our code in shared Google Colab sessions for most of the
quarter and didn't set up this GitHub repository until near the end of the project. We then committed the finished
code and results all at once, which is why the repository has very few commits and doesn't show who wrote each
file. The lists below do.

## DeShawn Walker

- Wrote and ran the Hough circle baseline: `src/hough_baseline.py`, including the 96-combination parameter
  grid search and frozen-parameter mode
- Wrote the shared scoring code in `src/common.py`: one-to-one matching at IoU ≥ 0.5, recall, mean IoU,
  precision, and bootstrap confidence intervals
- Ran Hough on Apollo 11 and Apollo 16 (Results table: Hough rows; `results/<site>/hough_results.csv`,
  `results/apollo11/hough_params_frozen.json`)
- Wrote the site comparison, `src/compare_sites.py`, which produces the main result
  (`results/comparison/site_comparison.png`, `comparison_table.csv`, `peak_angles.csv`)
- Presentation: "The question" (slide 1) and "Data and baseline" (slide 2)

## Eshaan Punalekar

- Selected the Apollo 11 frames and labeled the Apollo 11 craters (`data/apollo11/frames.csv`,
  `data/apollo11/labels_export.csv`, `data/apollo11/labels.csv`)
- Wrote `src/convert_labels.py`, which converts makesense.ai box exports to crater circles and saves the
  label overlay check (`results/<site>/labels_check.png`)
- Wrote the SAM 2.1 evaluation, `src/sam_eval.py`: automatic mode with the `default` and `tuned` presets,
  tiling, mask filtering, and de-duplication
- Ran SAM on Apollo 11 (default and tuned) and Apollo 16 (tuned) (Results table: SAM rows;
  `results/<site>/sam_*_results.csv`)
- Presentation: "The result" (slide 4) and half of the failure-analysis slide (where SAM fails)

## Adhith Jacob

- Built the LROC frame download, alignment, and cropping pipeline: `src/prepare_frames.py` and the Apollo 11
  crops in `data/apollo11/crops/`
- Wrote `src/find_common_crop.py` and built the Apollo 16 frame selection and crops (`data/apollo16/frames.csv`,
  `data/apollo16/crops/`)
- Labeled the Apollo 16 craters (`data/apollo16/labels_export.csv`, `data/apollo16/labels.csv`)
- Wrote `notebooks/run_pipeline.ipynb`, `README.md`, and `requirements.txt`
- Made the highlight video
- Presentation: the pipeline slide and half of the failure-analysis slide (where SAM fails)
