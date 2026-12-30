#!/usr/bin/env python3
"""Fundus image mosaicking after slides 18-41 (WLD features + RANSAC + seamless blending).

  python mosaic.py IMG1 IMG2 [IMG3 ...] -o out.png [--method wld|sift|asift|surf]
                   [--transform affine|homography] [--figure fig.png]

All images must come from ONE eye. See METHOD.md for slide references and choices.
"""
import argparse, json, sys, time
from dataclasses import dataclass, field
from pathlib import Path
import cv2
import numpy as np

SEED = 0


@dataclass
class Config:
    method: str = "wld"
    transform: str = "affine"
    work_width: int = 500        # features are computed on images reduced to this width
    max_kp: int = 6000
    sift_contrast: float = 0.01
    wld_blur: float = 2.0         # denoising before the 3x3 DE operator
    wld_gain: float = 20.0        # alpha in arctan(alpha * sum((xi-xc)/xc))
    ratio: float = 0.85
    ransac_px: float = 4.0        # at working scale
    refit_px: float = 8.0         # band for the final least-squares refit, at working scale
    ransac_iters: int = 20000
    min_inliers: int = 20
    scale_range: tuple = (0.85, 1.18)
    max_anisotropy: float = 1.12
    max_rotation: float = 25.0
    min_overlap: float = 0.10     # of the smaller field
    feather: float = 0.25         # mask ramp as a fraction of the field width (slide 27e)
    blend: str = "balanced"       # "slide" = slides 26-30 to the letter; see blend_pair


class MethodUnavailable(RuntimeError):
    pass


# ---------------------------------------------------------------- 1. preprocessing
def fundus_mask(img):
    """Background mask: 255 inside the camera's field of view."""
    s = 512 / max(img.shape[:2])
    small = cv2.GaussianBlur(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), 1)
    m = (small.max(axis=2) > 18).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.copyMakeBorder(m, 12, 12, 12, 12, cv2.BORDER_CONSTANT)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        raise ValueError("no fundus area found")
    m = np.zeros_like(m)
    cv2.drawContours(m, [max(cs, key=cv2.contourArea)], -1, 255, -1)   # also fills holes
    m = m[12:-12, 12:-12]
    m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    m = (m > 127).astype(np.uint8) * 255
    e = max(1, round(0.004 * img.shape[1]))                           # drop the dark rim
    return erode(m, e)


def erode(mask, r):
    """Erosion by r pixels, treating everything beyond the canvas as background."""
    p = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    return ((cv2.distanceTransform(p, cv2.DIST_L2, 5)[1:-1, 1:-1] > r) * 255).astype(np.uint8)


def enhance(img, mask):
    """Green channel, illumination flattened, CLAHE. Used for features only."""
    g = img[:, :, 1].astype(np.float32)
    w = (mask > 0).astype(np.float32)
    sig = img.shape[1] * 0.03 if img.shape[1] < 1200 else 30
    mean = cv2.GaussianBlur(g * w, (0, 0), sig) / np.maximum(cv2.GaussianBlur(w, (0, 0), sig), 1e-3)
    d = (g - mean) * w
    sd = np.sqrt(cv2.GaussianBlur(d * d, (0, 0), sig) / np.maximum(cv2.GaussianBlur(w, (0, 0), sig), 1e-3))
    z = 128 + 45 * d / (sd + 2)
    out = cv2.createCLAHE(2.0, (8, 8)).apply(np.clip(z, 1, 255).astype(np.uint8))
    out[mask == 0] = 128
    return out


# ---------------------------------------------------------------- 2. features
def differential_excitation(gray, blur, gain):
    """WLD differential excitation, xi = arctan(gain * sum_{3x3}(x_i - x_c) / x_c)."""
    x = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), blur) + 1.0
    k = np.ones((3, 3), np.float32)
    k[1, 1] = -8
    return np.arctan(gain * cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT) / x)


def wld_descriptors(gray, kps, cfg):
    """16x16 block -> 16 sub-blocks of 4x4 px -> 8-bin DE histogram each = 128-D, L2 normalised."""
    de = differential_excitation(gray, cfg.wld_blur, cfg.wld_gain)
    bins = np.clip(((de + np.pi / 2) / np.pi * 8).astype(int), 0, 7)
    # counts[y, x, b]: histogram of the 4x4 cell whose top-left pixel is (x, y)
    counts = np.stack([cv2.boxFilter((bins == b).astype(np.float32), -1, (4, 4), anchor=(0, 0),
                                     normalize=False, borderType=cv2.BORDER_CONSTANT)
                       for b in range(8)], axis=2)
    xy = np.round(np.array([k.pt for k in kps])).astype(int)
    d = [counts[xy[:, 1] - 8 + 4 * r, xy[:, 0] - 8 + 4 * c] for r in range(4) for c in range(4)]
    d = np.concatenate(d, axis=1)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)


def extract(gray, mask, cfg):
    """Returns (N x 2 points, N x 128 float32 descriptors)."""
    m = erode(mask, 14)      # keeps every 16x16 block off the field border
    sift = cv2.SIFT_create(nfeatures=cfg.max_kp, contrastThreshold=cfg.sift_contrast)
    if cfg.method == "wld":
        kps = sift.detect(gray, m)
        seen, uniq = set(), []                    # SIFT repeats a point once per orientation
        for k in kps:
            q = (round(k.pt[0]), round(k.pt[1]))
            if q not in seen:
                seen.add(q)
                uniq.append(k)
        kps = uniq
        d = wld_descriptors(gray, kps, cfg) if kps else None
    elif cfg.method == "sift":
        kps, d = sift.detectAndCompute(gray, m)
    elif cfg.method == "asift":
        # Fewer points per simulated view; the views together give more than plain SIFT.
        base = cv2.SIFT_create(nfeatures=cfg.max_kp // 12, contrastThreshold=cfg.sift_contrast)
        kps, d = cv2.AffineFeature_create(base).detectAndCompute(gray, m)
    elif cfg.method == "surf":
        try:
            surf = cv2.xfeatures2d.SURF_create(400)
        except (AttributeError, cv2.error) as e:
            raise MethodUnavailable("SURF is not in this OpenCV build (needs OPENCV_ENABLE_NONFREE)") from e
        kps, d = surf.detectAndCompute(gray, m)
    else:
        raise ValueError(cfg.method)
    if d is None or len(kps) < 4:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.array([k.pt for k in kps], np.float32), np.asarray(d, np.float32)


# ---------------------------------------------------------------- 3. matching
@dataclass
class Match:
    ok: bool
    reason: str
    inliers: int = 0
    tentative: int = 0
    M: np.ndarray = None          # 3x3, source -> destination
    src: np.ndarray = None
    dst: np.ndarray = None


def match(src, dst, cfg):
    (p1, d1), (p2, d2) = src, dst
    if len(p1) < 4 or len(p2) < 4:
        return Match(False, "too few keypoints")
    best = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [a for a, b in best if a.distance < cfg.ratio * b.distance]
    by_dst = {}                                    # one-to-one
    for g in good:
        if g.trainIdx not in by_dst or g.distance < by_dst[g.trainIdx].distance:
            by_dst[g.trainIdx] = g
    good = list(by_dst.values())
    a = np.float32([p1[g.queryIdx] for g in good]).reshape(-1, 2)
    b = np.float32([p2[g.trainIdx] for g in good]).reshape(-1, 2)
    if len(a):                                     # ASIFT finds one point in many views
        _, i = np.unique(np.round(np.hstack([a, b]) / 2), axis=0, return_index=True)
        a, b = a[np.sort(i)], b[np.sort(i)]
    if len(a) < 4:
        return Match(False, "too few tentative matches", 0, len(a))
    cv2.setRNGSeed(SEED)
    if cfg.transform == "affine":
        M, inl = cv2.estimateAffine2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=cfg.ransac_px,
                                      maxIters=cfg.ransac_iters, confidence=0.9999)
        M = None if M is None else np.vstack([M, [0, 0, 1]])
    else:
        M, inl = cv2.findHomography(a, b, cv2.RANSAC, cfg.ransac_px, maxIters=cfg.ransac_iters,
                                    confidence=0.9999)
    if M is None:
        return Match(False, "RANSAC found no transform", 0, len(a))
    inl = inl.ravel().astype(bool)
    # The retina is curved, so RANSAC locks onto one region and the rest drifts. Refit by least
    # squares on every match within a wider band, which spreads the error over the whole overlap.
    for _ in range(5 if cfg.refit_px and inl.sum() >= 8 else 0):
        e = np.linalg.norm(cv2.perspectiveTransform(a[None].astype(np.float64), M)[0] - b, axis=1)
        near = e < cfg.refit_px
        if near.sum() < 8:
            break
        if cfg.transform == "affine":
            X = np.linalg.lstsq(np.c_[a[near], np.ones(near.sum())], b[near], rcond=None)[0].T
            M2 = np.vstack([X, [0, 0, 1]])
        else:
            M2 = cv2.findHomography(a[near], b[near], 0)[0]
        if M2 is None:
            break
        M, inl = M2, near
    return Match(True, "ok", int(inl.sum()), len(a), M, a[inl], b[inl])


def plausible(m, src_mask, dst_mask, cfg):
    """None if the transform is believable for two photos of one eye, else the reason."""
    if not m.ok:
        return m.reason
    if m.inliers < cfg.min_inliers:
        return f"only {m.inliers} inliers (minimum {cfg.min_inliers})"
    h, w = src_mask.shape
    c = np.array([w / 2, h / 2, 1.0])
    q = m.M @ c
    if q[2] <= 0:
        return "degenerate homography"
    # local linear part at the image centre (equals the matrix itself for affine)
    J = (m.M[:2, :2] - np.outer(q[:2] / q[2], m.M[2, :2])) / q[2]
    if np.linalg.det(J) <= 0:
        return "mirrored transform"
    s = np.linalg.svd(J)[1]
    if s[1] < cfg.scale_range[0] or s[0] > cfg.scale_range[1]:
        return f"implausible scale {s[1]:.2f}-{s[0]:.2f}"
    if s[0] / s[1] > cfg.max_anisotropy:
        return f"implausible shear/stretch {s[0] / s[1]:.2f}"
    rot = abs(np.degrees(np.arctan2(J[1, 0] - J[0, 1], J[0, 0] + J[1, 1])))
    if rot > cfg.max_rotation:
        return f"implausible rotation {rot:.0f} deg"
    warped = cv2.warpPerspective(src_mask, m.M, (dst_mask.shape[1], dst_mask.shape[0]), flags=cv2.INTER_NEAREST)
    ov = np.count_nonzero(warped & dst_mask) / min(np.count_nonzero(src_mask), np.count_nonzero(dst_mask))
    if ov < cfg.min_overlap:
        return f"overlap only {ov:.0%}"
    return None


# ---------------------------------------------------------------- 5. blending
def lowpass_mask(mask1, width):
    """fmask1 = GaussianLPF(mask1), reaching 0 at the field border as in slide 27(e).

    A plain Gaussian of a binary mask is 0.5 at the border and leaks outside it, which would
    darken image 2 in a ring. The mask is therefore eroded first and the leak clipped."""
    ramp = max(2.0, width)
    s = min(1.0, 400 / max(mask1.shape))           # smooth result, so compute it small
    small = cv2.resize(mask1, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    small = (small > 127).astype(np.uint8) * 255
    e = erode(small, ramp * s / 2).astype(np.float32) / 255
    f = cv2.GaussianBlur(e, (0, 0), max(0.6, ramp * s / 5), borderType=cv2.BORDER_CONSTANT)
    f = cv2.resize(f, (mask1.shape[1], mask1.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.clip(f, 0, 1) * (mask1 > 0)


def blend_pair(image1, mask1, image2, mask2, ramp, mode="balanced"):
    """Slides 26-30, with inverted fmask1 (see METHOD.md on the slide-30 typo).

    mode "slide":    fmask1 is the low-pass filtered mask1 and nothing else. It leaves a seam where
                     the border of image 2 crosses the soft rim of image 1 (there fmask1 < 1, but
                     result2 switches to pure image 1).
    mode "balanced": same formula, but in the overlap fmask1 is divided by (fmask1 + fmask2), so it
                     is 1 on the border of image 2 and 0 on the border of image 1. No seam."""
    i1, i2 = image1.astype(np.float32), image2.astype(np.float32)
    f = lowpass_mask(mask1, ramp)
    if mode == "balanced":
        g = lowpass_mask(mask2, ramp)
        f = np.where(mask1 > 0, (f + 1e-4) / (f + g + 2e-4), 0)
    f = f[..., None]
    m1, m2 = mask1 > 0, mask2 > 0
    blend = i1 * f + i2 * (1 - f)
    result1 = blend * m2[..., None]
    result2 = i1 * np.logical_xor(m1, m2)[..., None]
    return np.clip(result1 + result2 + 0.5, 0, 255).astype(np.uint8)


def paste_pair(image1, mask1, image2, mask2):
    """Stitching without blending: image 1 simply covers image 2."""
    return np.where((mask1 > 0)[..., None], image1, np.where((mask2 > 0)[..., None], image2, 0)).astype(np.uint8)


# ---------------------------------------------------------------- 4. mosaic assembly
@dataclass
class Mosaic:
    blended: np.ndarray
    unblended: np.ndarray
    mask: np.ndarray
    transforms: dict              # image index -> 3x3, full-res image -> mosaic canvas
    steps: list
    unplaced: dict
    seconds: float
    matches: list = field(default_factory=list)   # per step: working-scale mosaic, new image, inliers
    literal: np.ndarray = None    # slide-formula blend, only with keep_literal


def build_mosaic(images, cfg, keep_literal=False):
    """images: list of BGR arrays of one eye. Returns a Mosaic, or raises ValueError if no pair fits."""
    t0 = time.perf_counter()
    n = len(images)
    s = min(1.0, cfg.work_width / max(i.shape[1] for i in images))
    S, Si = np.diag([s, s, 1.0]), np.diag([1 / s, 1 / s, 1.0])
    ramp = cfg.feather * max(i.shape[1] for i in images)

    def features(img, mask):
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        sm = (cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA) > 127)
        sm = sm.astype(np.uint8) * 255
        return extract(enhance(small, sm), sm, cfg), sm

    masks = [fundus_mask(i) for i in images]
    imgs = [np.where((m > 0)[..., None], i, 0).astype(np.uint8) for i, m in zip(images, masks)]
    feats = [features(i, m) for i, m in zip(imgs, masks)]

    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            m = match(feats[j][0], feats[i][0], cfg)
            why = plausible(m, feats[j][1], feats[i][1], cfg)
            pairs.append((m.inliers if why is None else -1, i, j, m, why))
    score, i0, j0, m0, _ = max(pairs, key=lambda p: (p[0], -p[1], -p[2]))
    if score < 0:
        raise ValueError("no pair could be registered: " +
                         "; ".join(f"{i}-{j}: {w}" for _, i, j, _, w in pairs))

    canvas = {"img": imgs[i0], "raw": imgs[i0], "mask": masks[i0], "lit": imgs[i0]}
    T = {i0: np.eye(3)}
    steps, all_matches = [], []

    def add(k, m):
        nonlocal T
        all_matches.append((cv2.resize(canvas["img"], None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                            cv2.resize(imgs[k], None, fx=s, fy=s, interpolation=cv2.INTER_AREA), m.dst, m.src))
        M = Si @ m.M @ S                           # full-res image k -> current canvas
        h, w = imgs[k].shape[:2]
        c = cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), M)[0]
        H, W = canvas["mask"].shape
        lo = np.floor(np.minimum(c.min(0), 0)).astype(int)
        hi = np.ceil(np.maximum(c.max(0), [W, H])).astype(int)
        shift = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]])
        W2, H2 = (hi - lo).tolist()

        def grow(a):
            return cv2.copyMakeBorder(a, int(-lo[1]), int(H2 - H + lo[1]), int(-lo[0]), int(W2 - W + lo[0]),
                                      cv2.BORDER_CONSTANT)
        i1, r1, m1 = grow(canvas["img"]), grow(canvas["raw"]), grow(canvas["mask"])
        i2 = cv2.warpPerspective(images[k], shift @ M, (W2, H2), flags=cv2.INTER_CUBIC)
        m2 = (cv2.warpPerspective(masks[k], shift @ M, (W2, H2), flags=cv2.INTER_LINEAR) > 200).astype(np.uint8) * 255
        i2[m2 == 0] = 0
        out, raw, un = blend_pair(i1, m1, i2, m2, ramp, cfg.blend), paste_pair(r1, m1, i2, m2), m1 | m2
        y, x = np.where(un.any(1))[0], np.where(un.any(0))[0]     # crop to content
        y0, y1, x0, x1 = int(y[0]), int(y[-1]) + 1, int(x[0]), int(x[-1]) + 1
        crop = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
        if keep_literal:
            canvas["lit"] = blend_pair(grow(canvas["lit"]), m1, i2, m2, ramp, "slide")[y0:y1, x0:x1]
        canvas.update(img=out[y0:y1, x0:x1], raw=raw[y0:y1, x0:x1], mask=un[y0:y1, x0:x1])
        T = {q: crop @ shift @ t for q, t in T.items()}
        T[k] = crop @ shift @ M
        steps.append({"added": k, "inliers": m.inliers, "tentative": m.tentative})

    add(j0, m0)
    steps[0]["onto"] = i0
    left, unplaced = [k for k in range(n) if k not in (i0, j0)], {}
    while left:
        fm, sm = features(canvas["img"], canvas["mask"])
        cand = []
        for k in left:
            m = match(feats[k][0], fm, cfg)
            why = plausible(m, feats[k][1], sm, cfg)
            cand.append((m.inliers if why is None else -1, k, m, why))
        sc, k, m, _ = max(cand, key=lambda c: (c[0], -c[1]))
        if sc < 0:
            unplaced = {k: w for _, k, _, w in cand}
            break
        add(k, m)
        left.remove(k)
    return Mosaic(canvas["img"], canvas["raw"], canvas["mask"], T, steps, unplaced,
                  time.perf_counter() - t0, all_matches,
                  canvas["lit"] if keep_literal else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--method", default="wld", choices=["wld", "sift", "asift", "surf"])
    ap.add_argument("--transform", default="affine", choices=["affine", "homography"])
    ap.add_argument("--blend", default="balanced", choices=["balanced", "slide"])
    ap.add_argument("--unblended", help="also save the stitch without blending")
    a = ap.parse_args()
    if len(a.images) < 2:
        ap.error("need at least two images")
    if len({Path(p).resolve() for p in a.images}) != len(a.images):
        ap.error("the same image was given twice")
    imgs = [cv2.imread(p) for p in a.images]
    if any(i is None for i in imgs):
        sys.exit("cannot read " + ", ".join(p for p, i in zip(a.images, imgs) if i is None))
    try:
        r = build_mosaic(imgs, Config(method=a.method, transform=a.transform, blend=a.blend))
    except (ValueError, MethodUnavailable) as e:
        sys.exit(f"FAILED: {e}")
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.output, r.blended)
    if a.unblended:
        cv2.imwrite(a.unblended, r.unblended)
    print(json.dumps({"placed": [a.images[k] for k in r.transforms], "steps": r.steps,
                      "unplaced": {a.images[k]: w for k, w in r.unplaced.items()},
                      "seconds": round(r.seconds, 1), "size": r.blended.shape[:2]}, indent=1))
    sys.exit(3 if r.unplaced else 0)


if __name__ == "__main__":
    main()
