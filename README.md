<div align="center">

# RetinaWeave

**Stitching overlapping fundus photos of one eye into a single wide-field retinal mosaic**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5c3ee8?logo=opencv&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

[Overview](#overview) · [Samples](#samples) · [Results](#results) · [Repository structure](#repository-structure) · [Getting started](#getting-started) · [Data](#data) · [Citation](#citation)

</div>

## Overview

A fundus camera sees only part of the retina at a time. RetinaWeave registers several overlapping photos of the same eye and blends them into one image with a larger field of view.

1. **Preprocess.** Find the field of view, and enhance the contrast for feature extraction only. The original colors are blended.
2. **Describe.** Compute the differential excitation of the Weber Local Descriptor (WLD) around SIFT keypoints: 16 sub-blocks with 8 bins each, 128 values in total.
3. **Match.** Apply a ratio test, then RANSAC with an affine transform or a homography.
4. **Assemble.** Start with the pair with most inliers, then keep adding the photo that best matches the current mosaic. Implausible transforms are rejected and reported.
5. **Blend.** Combine the photos with low-pass filtered masks, so that no seam is visible.

<p align="center">
  <img src="images/retinaweave_architecture.png" width="900" alt="Pipeline in nine panels. Top row: four input fundus photos, the enhanced green channel, the differential excitation image, and a 16 by 16 pixel block at one keypoint with its 128-value WLD descriptor. Bottom row: matched points between two photos, a table of inliers per pair, the aligned photos without blending, the blending weight, and the final mosaic. A dashed arrow shows that the steps repeat with the current mosaic and the remaining photos.">
</p>

SIFT and ASIFT run through the same pipeline as baselines. [`METHOD.md`](METHOD.md) describes every step, all settings and how a mosaic is judged correct.

> [!IMPORTANT]
> This is research code. It is not a medical device and is not intended for clinical use.

## Samples

Four photos of one eye, the inlier matches at each step, and the mosaic without and with blending:

<p align="center">
  <img src="results/figures/MFIDDR_01103486_left_4images_wld.png" width="850" alt="Top row: four fundus photos centered on the macula, on the optic disc, above the disc and below the disc. Middle row: colored lines joining matched points at three steps. Bottom row: the mosaic without blending, with visible circular edges, and two blended versions.">
</p>

More examples are in [`results/figures`](results/figures), and full-resolution mosaics are in [`results/mosaics`](results/mosaics).

## Results

These numbers come from a quick check on 4 eyes, where one eye is 25 percentage points. They show that the code works, but are too few to rank the methods.

**Correct mosaics on the MFIDDR sample.** All photos were placed in every run. A mosaic only counts as correct if the vessels also line up across every overlap.

| Method | 2 photos | 3 photos | 4 photos | Mean time, 2 / 3 / 4 photos |
| --- | :---: | :---: | :---: | :---: |
| WLD, affine | 4 of 4 | 3 of 4 | 1 of 4 | 0.9 / 2.4 / 5.8 s |
| WLD, homography | 4 of 4 | 4 of 4 | 3 of 4 | 1.4 / 4.4 / 7.9 s |
| SIFT, affine | 4 of 4 | 3 of 4 | 3 of 4 | 1.6 / 3.7 / 6.8 s |
| ASIFT, affine | 4 of 4 | 4 of 4 | 0 of 4 | 16.0 / 66.3 / 105.4 s |

**Registration error on COph100.** 27 image pairs from 10 eyes, 640 pixels wide, measured with the ground-truth points of the dataset.

| Method | Pairs registered | Median error | Within 10 px, all pairs |
| --- | :---: | :---: | :---: |
| WLD | 22 of 27 | 3.5 px | 82% |
| SIFT | 22 of 27 | 3.2 px | 78% |
| ASIFT | 26 of 27 | 3.3 px | 93% |

**Known limits.** With four photos, small errors add up because the retina is curved and an affine transform is flat. The sample `MFIDDR_04780413_right_4images_wld` shows this: a thin vessel at the right edge is doubled.

## Repository structure

| Path | Contents |
| --- | --- |
| [`mosaic.py`](mosaic.py) | The full pipeline, with a command-line interface |
| [`quality.py`](quality.py) | Checks whether two registered photos line up, without using keypoints |
| [`run_all.py`](run_all.py) | Runs all experiments, and writes the tables and figures |
| [`download_fundus_data.py`](download_fundus_data.py) | Downloads the public datasets |
| [`METHOD.md`](METHOD.md) | Method, settings, evaluation and data sources |
| [`images`](images) | Pipeline figure |
| [`results`](results) | Sample mosaics, figures and result tables |

## Getting started

### Install

```bash
git clone https://github.com/muhamadusman/RetinaWeave.git
cd RetinaWeave
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Stitch your own photos

All photos must show the same eye:

```bash
python mosaic.py photo1.jpg photo2.jpg photo3.jpg -o mosaic.png
```

| Option | Default | Description |
| --- | --- | --- |
| `--method` | `wld` | `wld`, `sift`, `asift` or `surf`. SURF needs an OpenCV build with non-free modules |
| `--transform` | `affine` | `affine` or `homography` |
| `--blend` | `balanced` | `balanced`, or `slide` for the original formula, which leaves a faint seam |
| `--unblended` | – | Also save the mosaic without blending to this path |

### Reproduce the results

Get the data (about 3 GB), then run the quick check:

```bash
git clone https://github.com/mfiddr/MFIDDR.git fundus_data/MFIDDR
python download_fundus_data.py coph100 ridirp_stack
python run_all.py
```

To use all 24 MFIDDR eyes and all 100 COph100 eyes, choose a number of parallel processes that suits your machine:

```bash
python run_all.py --full --workers 16
```

The full run takes much longer, mostly because of ASIFT. Results are written to `results/` and replace the ones there.

## Data

The datasets are not included.

| Dataset | Used for | License |
| --- | --- | --- |
| [MFIDDR](https://github.com/mfiddr/MFIDDR) sample | Mosaics: 24 eyes with 4 fields each | MIT |
| [COph100](https://doi.org/10.6084/m9.figshare.27061084) | Registration error: ground-truth points | CC BY 4.0 |
| [RIDIRP](https://doi.org/10.6084/m9.figshare.24565762) | The photos that COph100 refers to | CC0 |

`run_all.py` can also evaluate [FIRE](https://projects.ics.forth.gr/cvrl/fire/) if it is placed in `fundus_data/FIRE`. The official download was offline in December 2026, so that part has only been tested on synthetic pairs.

## Citation

If you use this code in your research, please cite this repository:

```bibtex
@software{akbar2026retinaweave,
  title  = {RetinaWeave},
  author = {Akbar, Muhammad Usman},
  year   = {2026},
  url    = {https://github.com/muhamadusman/RetinaWeave}
}
```

## License

Released under the [MIT License](LICENSE). The sample images are derived from MFIDDR, Copyright (c) 2022 mifddr, also under the MIT License; see [`results/LICENSE-MFIDDR`](results/LICENSE-MFIDDR).
