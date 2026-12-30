"""Feature-independent check of a registration: do small patches of two images line up?

A grid of patches from image A is searched for in image B after B was warped onto A. The
displacement of the best normalised-correlation peak is the local residual misalignment. It uses
neither keypoints nor descriptors, so it does not favour any of the compared methods."""
import cv2
import numpy as np
from mosaic import enhance, fundus_mask

WIDTH = 1062            # half of the MFIDDR width
PATCH, SEARCH, STEP, MIN_NCC = 72, 40, 40, 0.55
# thresholds for "registered correctly", as a fraction of image width
MAX_MEDIAN, MAX_P90, MIN_PATCHES, MIN_RELIABLE = 0.005, 0.0125, 8, 0.30


def prepare(img):
    s = WIDTH / img.shape[1]
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    m = fundus_mask(small)
    return {"g": cv2.GaussianBlur(enhance(small, m), (0, 0), 2.0), "m": m, "s": s, "w": img.shape[1]}


def residual(a, b, M_ba):
    """a, b from prepare(); M_ba maps full-res b to full-res a. Distances in full-res px of a."""
    M = np.diag([a["s"], a["s"], 1]) @ M_ba @ np.diag([1 / b["s"], 1 / b["s"], 1])
    h, w = a["g"].shape
    g = cv2.warpPerspective(b["g"], M, (w, h), flags=cv2.INTER_LINEAR, borderValue=128)
    m = cv2.warpPerspective(b["m"], M, (w, h), flags=cv2.INTER_NEAREST)
    both = ((m > 0) & (a["m"] > 0)).astype(np.uint8)
    r, dist, tried = PATCH // 2, [], 0
    inner = cv2.erode(both, np.ones((PATCH + 1, PATCH + 1), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    for y in range(r + SEARCH, h - r - SEARCH, STEP):
        for x in range(r + SEARCH, w - r - SEARCH, STEP):
            if not inner[y, x]:
                continue
            t = a["g"][y - r:y + r, x - r:x + r]
            if t.std() < 14:                       # featureless, cannot be located
                continue
            tried += 1
            c = cv2.matchTemplate(g[y - r - SEARCH:y + r + SEARCH, x - r - SEARCH:x + r + SEARCH], t,
                                  cv2.TM_CCOEFF_NORMED)
            _, v, _, p = cv2.minMaxLoc(c)
            if v >= MIN_NCC:
                dist.append(np.hypot(p[0] - SEARCH, p[1] - SEARCH) / a["s"])
    dist = np.array(dist)
    out = {"overlap": both.sum() / max(1, min((a["m"] > 0).sum(), (b["m"] > 0).sum())), "tried": tried, "reliable": len(dist),
           "median": float(np.median(dist)) if len(dist) else np.inf,
           "p90": float(np.percentile(dist, 90)) if len(dist) else np.inf}
    out["correct"] = bool(len(dist) >= MIN_PATCHES and len(dist) >= MIN_RELIABLE * tried and
                          out["median"] <= MAX_MEDIAN * a["w"] and out["p90"] <= MAX_P90 * a["w"])
    return out
