# Method

Replication of "Fundus Image Mosaic Generation For Large Field Of View", slides 18-41 of a reading group
presentation from 11 February 2019. Slide numbers below refer to it.

## 1. What the slides say, and where it is in the code

| Slide | Content | Code |
|---|---|---|
| 18-20 | Goal: join several fundus photos of one patient into one larger field of view | - |
| 21 | Block diagram: preprocessing, feature extraction, similarity matrix, alignment, blending, final mosaic | `build_mosaic` |
| 22 | WLD features; RANSAC inliers between images; start with the combination with most inliers; compare the current mosaic with all other images; add the most similar one; blend | `build_mosaic` |
| 23 | Differential excitation (DE) only; 16x16 block; 4x4 sub-blocks; 8-bin DE histogram per sub-block; 16 x 8 = 128-D; RANSAC for matching | `differential_excitation`, `wld_descriptors`, `match` |
| 24-25 | Matched inliers and an unblended 2-image mosaic | `results/figures/` |
| 26 | Flow chart of the blending | `blend_pair` |
| 27-28 | Pictures of every intermediate: masks, smoothed mask 1 (e), **inverted (e)** (f), image1*e, image2*f, sum, times mask 2, XOR, image1*XOR | `lowpass_mask`, `blend_pair` |
| 29 | Result without and with blending | `results/figures/` |
| 30 | The blending as eight written steps | `blend_pair` |
| 31 | Data: 56 images, 15 patients, Topcon NW 200, private (AFIO) | not available |
| 32-36 | Accuracy of SURF, SIFT, ASIFT and WLD for 2, 3, 5 and 6 images | `results/metrics.csv` |
| 37 | Time for 2 and 3 images (no unit given) | `results/metrics.csv` |
| 38-41 | Example mosaics of 3, 3, 5 and 6 images | `results/figures/` |

**Slide 30 against slides 27-28.** Slide 30 multiplies image 2 by "inverted fmask2". Slides 27(f) and
28(h) show the inverse of (e), which is fmask1, and the flow chart on slide 26 also inverts the filtered
mask of image 1. Only fmask1 makes the two weights add up to 1. The code uses `1 - fmask1`.

## 2. What the slides leave open, and what was chosen

| Open point | Choice |
|---|---|
| Background mask | Brightest channel > 18 after light smoothing, closing and opening, largest region, holes filled, rim trimmed by 0.4 % of the width |
| Preprocessing | Green channel, local mean and contrast normalised, CLAHE (clip 2, 8x8). Used for features only; original colours are blended |
| Working size | Features are computed on images reduced to 500 px width, for every method. Mosaics are composed at full resolution |
| Keypoint detector | SIFT keypoints (contrast threshold 0.01, at most 6000). The slides name none. WLD therefore shares SIFT's detector and differs in the descriptor |
| DE formula | arctan(20 * sum(x_i - x_c) / x_c) over the 3x3 neighbourhood, after Gaussian smoothing with sigma 2. The factor 20 spreads the values over the 8 bins, which otherwise almost all fall in the middle two |
| DE histogram | 8 equal bins over (-pi/2, pi/2), hard assignment, L2-normalised 128-D vector. No rotation or scale normalisation, as none is mentioned |
| "Divided into 16x16 blocks" | One 16x16 block centred on each keypoint |
| Descriptor matching | Euclidean nearest neighbour, ratio test 0.85, one-to-one |
| Transform | Affine by default, `--transform homography` as an option |
| RANSAC | 4 px threshold at working size, up to 20000 iterations, seed 0 |
| Final fit | Least-squares refit on all matches within 8 px. The retina is curved, so plain RANSAC fits one region well and lets the rest drift, which shows as doubled vessels |
| Similarity between images | Number of RANSAC inliers |
| Rejection rules | Under 20 inliers, scale outside 0.85-1.18, stretch above 1.12, rotation above 25 degrees, mirroring, or overlap under 10 %. Rejected images are reported, not forced in |
| Which image is "image 1" | The current mosaic. The new photo is image 2 |
| Gaussian filter | fmask1 is 0 at the field border and reaches 1 a quarter of the field width inside. This was measured from the picture on slide 27(e). A plain Gaussian of a binary mask is 0.5 at the border and would leave a dark ring |
| ASIFT | OpenCV `AffineFeature` around SIFT, at most 500 keypoints per simulated view (about 20000 per photo) |
| SURF | Not in the installed OpenCV build (needs the non-free option). Skipped, not replaced |

### One deliberate change to the blending

The slide formula, taken literally, still leaves a faint seam. Where the border of image 2 crosses the soft
rim of image 1, fmask1 is below 1 on one side, while the other side is pure image 1. The final mosaics
use the same formula, but inside the overlap fmask1 is divided by (fmask1 + fmask2). It is then exactly 1
on the border of image 2 and 0 on the border of image 1, and the seam goes away. Every figure shows both
versions; `mosaic.py --blend slide` gives the literal one.

### Settings were tuned on part of the test data

Working size, DE factor, smoothing and the refit were chosen on 4 of the 24 MFIDDR eyes (patients 20_28096452
and 3404_89595049), using all pairs of views. The accuracy figures include those eyes. The settings
were tuned for WLD and then used unchanged for SIFT and ASIFT.

## 3. What counts as "correct"

The slides do not define it. Here a mosaic is correct only if **all** of these hold:

1. every requested image was placed;
2. for every two placed images that share enough textured overlap (at least 8 test patches), the overlap lines up:
   72 px patches of one image are searched in the other at half resolution (+-40 px), and of the patches
   - at least 8, and at least 30 %, are found with correlation >= 0.55,
   - the median displacement is at most 0.5 % of the image width (10.6 px of 2124),
   - the 90th percentile is at most 1.25 % (26.6 px);
3. every image took part in at least one such test.

A main vessel is about 15-25 px wide, so vessels may be off by about half their width. The test
(`quality.py`) uses no keypoints or descriptors, so it favours none of the methods. Checks on it: with a known extra shift
of 20 px or more, 0 of 6 good pairs still passed; with 0 or 10 px, 6 of 6 passed.

## 4. Experiments

- **Quick check or full run.** `run_all.py` uses the first 4 MFIDDR eyes and the first 10 COph100 eyes in sorted order.
  `--full` uses all 24 and 100. The numbers in `results/` come from the quick check. With 4 eyes,
  one eye is 25 percentage points, so they show that the code works, not which method is better.
- **2, 3 and 4 images** always means the same views for every method: macula + disc; plus above the disc; plus
  below the disc. Taking the easiest pair of each eye would flatter the results.
- **5 and 6 images** were not run. No eye here has that many distinct fields. MFIDDR has 4 per eye. Some COph100 eyes have
  5 or more photos, but these are repeat visits of nearly the same field, weeks apart.
- **Unit of counting** is the eye. The slides count patients.
- **Negative control**: photos of different patients are matched, and all of them must be rejected.
  The quick check has only 4 such pairs. While tuning, all 264 pairs in the sample were tried with WLD and SIFT, and
  none was accepted (at most 7 inliers, where 20 are needed).
- **Registration error** is the mean distance between ground-truth points after registration. FIRE could not be
  downloaded, so it was measured on COph100. The FIRE code is written and was tested on synthetic pairs with a
  known transform; it has never seen the real FIRE files.
- **Time** is wall time of `build_mosaic` (features, matching, blending at full resolution), one thread per mosaic,
  six mosaics in parallel, on a 10-core Mac.

## 5. Data

| Set | Status | Use |
|---|---|---|
| MFIDDR sample | 12 patients, 24 eyes, 4 views each (2124 x 2056) | Mosaics |
| COph100 | Downloaded. It holds labels and vessel-painted overlays, not photos | Registration error |
| RIDIRP `images_stack.zip` (2.7 GB, CC0) | Downloaded: the 324 photos COph100 refers to were copied from it, the rest is unused | Photos for COph100 |
| FIRE | Not available: the official page returns 404, and the web archive refused automated requests | Not used |
| RODREP | Not available: the torrent site refuses the Python client the script uses (HTTP 403, code 1010), and rodrep.com does not resolve | Not used |

`download_fundus_data.py` was changed in one way: a `ridirp_stack` job was added. `manifest.csv` lists
every photo available to the scripts. COph100 separates the two eyes of a patient but does not say which is left or right.
