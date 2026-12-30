#!/usr/bin/env python3
"""Runs every experiment and writes manifest.csv and results/.

  python run_all.py                 # quick check: 4 MFIDDR eyes, 10 COph100 eyes, a few minutes
  python run_all.py --full          # all eyes; slow, mostly because of ASIFT
  python run_all.py mfiddr figures  # selected stages: prepare manifest mfiddr control coph100 fire figures
  python run_all.py --full --workers 16
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_v] = "1"
import csv, itertools, json, re, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import zipfile
import cv2
import numpy as np
import mosaic as mo
import quality

ROOT = Path(__file__).resolve().parent
DATA, RES = ROOT / "fundus_data", ROOT / "results"
METHODS = ["wld", "sift", "asift", "surf"]
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
FULL = "--full" in sys.argv
QUICK_EYES, QUICK_COPH_EYES = 4, 10       # the first ones in sorted order, not hand-picked
VIEWS = {1: "F1-macula", 2: "F2-disc", 3: "F3-above-disc", 4: "F4-below-disc"}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path.relative_to(ROOT), len(rows), "rows", flush=True)


def surf_available():
    try:
        cv2.xfeatures2d.SURF_create(400)
        return True
    except (AttributeError, cv2.error):
        return False


def pool_map(fn, jobs):
    with ProcessPoolExecutor(WORKERS) as p:
        return list(p.map(fn, jobs))


# ------------------------------------------------------------------ prepare
def prepare():
    """Unpack the archives and give COph100 its photos, which it only refers to by name."""
    sample = ROOT / "MFIDDR_sample.zip"
    if sample.exists() and not (DATA / "MFIDDR").exists():
        zipfile.ZipFile(sample).extractall(DATA)
    coph, photos = DATA / "COph100", DATA / "RIDIRP/images_stack.zip"
    if (coph / "COph100.zip").exists() and not (coph / "extracted").exists():
        zipfile.ZipFile(coph / "COph100.zip").extractall(coph / "extracted")
    if (coph / "extracted").exists() and photos.exists():
        with zipfile.ZipFile(photos) as z:
            names = {Path(n).name: n for n in z.namelist()}
            for j in sorted((coph / "extracted").glob("*/*.json")):
                jpg = j.with_suffix(".jpg")
                if not jpg.exists():
                    jpg.write_bytes(z.read(names[jpg.name]))
    print("MFIDDR photos:", len(list(DATA.glob("MFIDDR/sample/*/*.jpg"))),
          " COph100 photos:", len(list(DATA.glob("COph100/extracted/*/*.jpg"))))


# ------------------------------------------------------------------ manifest
def manifest():
    rows = []
    for p in sorted((DATA / "MFIDDR").glob("sample/*/*.jpg")):
        _, patient, eye, view = p.stem.split("_")
        rows.append(dict(dataset="MFIDDR", patient=patient, eye=eye, visit="1",
                         view=VIEWS[(int(view) - 1) % 4 + 1], path=p))
    for p in sorted((DATA / "COph100/extracted").glob("*/*.jpg")):
        m = re.search(r"_S(\d+)_(\d+)$", p.stem)       # sNN = session; second eye has a "-1" folder
        eye = "eye2 (side not given)" if p.parent.name.endswith("-1") else "eye1 (side not given)"
        rows.append(dict(dataset="COph100", patient=p.parent.name[:3], eye=eye, visit=str(int(m[1])),
                         view="image-" + m[2], path=p))
    for p in sorted((DATA / "FIRE").rglob("*.jpg")):
        m = re.fullmatch(r"([ASP]\d+)_([12])", p.stem)
        if m:
            rows.append(dict(dataset="FIRE", patient=m[1], eye="not given", visit="", view=m[2], path=p))
    for r in rows:
        r["path"] = str(r["path"].relative_to(ROOT))
    write_csv(ROOT / "manifest.csv", rows)
    return rows


def mfiddr_eyes():
    eyes = defaultdict(dict)
    for r in csv.DictReader(open(ROOT / "manifest.csv")):
        if r["dataset"] == "MFIDDR":
            eyes[r["patient"], r["eye"]][r["view"]] = r["path"]
    eyes = sorted(eyes.items())
    return {k: [v[VIEWS[i]] for i in (1, 2, 3, 4)] for k, v in (eyes if FULL else eyes[:QUICK_EYES])}


# ------------------------------------------------------------------ mosaics on MFIDDR
def judge(images, r):
    """See METHOD.md, 'What counts as correct'."""
    q = {k: quality.prepare(images[k]) for k in r.transforms}
    checks, seen = [], set()
    for a, b in itertools.combinations(sorted(r.transforms), 2):
        c = quality.residual(q[a], q[b], np.linalg.inv(r.transforms[a]) @ r.transforms[b])
        if c["tried"] >= quality.MIN_PATCHES:
            checks.append((a, b, c))
            seen |= {a, b}
    ok = not r.unplaced and seen == set(range(len(images))) and all(c["correct"] for *_, c in checks)
    return ok, checks


def mosaic_job(job):
    eye, n, method, transform, paths = job
    cv2.setNumThreads(1)
    row = dict(patient=eye[0], eye=eye[1], n_images=n, method=method, transform=transform, placed=0, correct=False,
               inliers="", worst_median_px="", worst_p90_px="", seconds="", note="")
    images = [cv2.imread(str(ROOT / p)) for p in paths[:n]]
    try:
        r = mo.build_mosaic(images, mo.Config(method=method, transform=transform))
    except ValueError as e:
        row["note"] = str(e)
        return row
    ok, checks = judge(images, r)
    bad = [f"views {a + 1}-{b + 1} misaligned (median {c['median']:.0f}, p90 {c['p90']:.0f} px, "
           f"{c['reliable']}/{c['tried']} patches)" for a, b, c in checks if not c["correct"]]
    bad += [f"view {k + 1} not placed: {w}" for k, w in r.unplaced.items()]
    row.update(placed=len(r.transforms), correct=ok, inliers="/".join(str(s["inliers"]) for s in r.steps),
               worst_median_px=round(max(c["median"] for *_, c in checks), 1) if checks else "",
               worst_p90_px=round(max(c["p90"] for *_, c in checks), 1) if checks else "",
               seconds=round(r.seconds, 2), note="; ".join(bad))
    return row


def mfiddr():
    eyes = mfiddr_eyes()
    setups = [(m, "affine") for m in METHODS if m != "surf" or surf_available()] + [("wld", "homography")]
    jobs = [(e, n, m, t, p) for m, t in setups for n in (2, 3, 4) for e, p in eyes.items()]
    rows = pool_map(mosaic_job, jobs)
    write_csv(RES / "per_eye.csv", rows)
    out = []
    for m, t in setups:
        for n in (2, 3, 4):
            g = [r for r in rows if (r["method"], r["transform"], r["n_images"]) == (m, t, n)]
            c = sum(r["correct"] for r in g)
            sec = [r["seconds"] for r in g if r["seconds"] != ""]
            out.append(dict(dataset="MFIDDR sample", method=m, transform=t, n_images=n, eyes_attempted=len(g),
                            all_images_placed=sum(r["placed"] == n for r in g), correct=c,
                            accuracy_pct=round(100 * c / len(g), 1),
                            mean_seconds=round(float(np.mean(sec)), 2) if sec else ""))
    if not surf_available():
        for n in (2, 3, 4):
            out.append(dict(dataset="MFIDDR sample", method="surf", transform="affine", n_images=n, eyes_attempted=0,
                            all_images_placed="", correct="", accuracy_pct="not run: OpenCV build has no SURF",
                            mean_seconds=""))
    write_csv(RES / "metrics.csv", out)


# ------------------------------------------------------------------ pairwise registration
def features_job(job):
    path, method = job
    cv2.setNumThreads(1)
    cfg = mo.Config(method=method)
    img = cv2.imread(str(ROOT / path))
    s = min(1.0, cfg.work_width / img.shape[1])
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    m = mo.fundus_mask(small)
    return mo.extract(mo.enhance(small, m), m, cfg), m, s


_F = {}


def register_job(job):
    """Register image b onto image a; returns (inliers, rejection reason, full-res 3x3)."""
    a, b, method = job
    cv2.setNumThreads(1)
    cfg = mo.Config(method=method)
    (fa, ma, sa), (fb, mb, sb) = _F[a], _F[b]
    m = mo.match(fb, fa, cfg)
    why = mo.plausible(m, mb, ma, cfg)
    return m.inliers, why, None if why else np.diag([1 / sa, 1 / sa, 1]) @ m.M @ np.diag([sb, sb, 1])


def _init(f):
    _F.update(f)


def register_pairs(pairs, method):
    paths = sorted({p for q in pairs for p in q[:2]})
    feats = dict(zip(paths, pool_map(features_job, [(p, method) for p in paths])))
    with ProcessPoolExecutor(WORKERS, initializer=_init, initargs=(feats,)) as p:
        return list(p.map(register_job, [(a, b, method) for a, b, *_ in pairs], chunksize=4))


def control():
    """Photos of different patients must never be joined."""
    eyes = mfiddr_eyes()
    out = []
    for m in ("wld", "sift", "asift"):
        pairs = [(p[1], q[1]) for (k, p), (l, q) in itertools.combinations(eyes.items(), 2) if k[0] != l[0]]
        if m == "asift":
            pairs = pairs[::4] if FULL else pairs                  # slow matcher
        r = register_pairs(pairs, m)
        out.append(dict(method=m, wrong_pairs_tried=len(pairs), wrongly_accepted=sum(w is None for _, w, _ in r),
                        most_inliers=max(i for i, *_ in r)))
    write_csv(RES / "negative_control.csv", out)


def score_points(name, pairs, thresholds, width_note):
    """pairs: (path a, path b, pts a, pts b, category). Error = mean distance of the mapped points."""
    detail, summary = [], []
    for m in ("wld", "sift", "asift"):
        for (a, b, pa, pb, cat), (inl, why, M) in zip(pairs, register_pairs(pairs, m)):
            err = "" if M is None else round(float(np.linalg.norm(
                cv2.perspectiveTransform(pb[None], M)[0] - pa, axis=1).mean()), 2)
            detail.append(dict(method=m, category=cat, a=a, b=b, inliers=inl, mean_error_px=err, rejected=why or ""))
    for a, b, pa, pb, cat in pairs:            # the best any affine can do on these points, and doing nothing
        X = np.linalg.lstsq(np.c_[pb, np.ones(len(pb))], pa, rcond=None)[0]
        for label, q in (("(affine fitted to the ground truth)", np.c_[pb, np.ones(len(pb))] @ X), ("(no registration)", pb)):
            detail.append(dict(method=label, category=cat, a=a, b=b, inliers="",
                               mean_error_px=round(float(np.linalg.norm(q - pa, axis=1).mean()), 2), rejected=""))
    cats = ["all"] + sorted({p[4] for p in pairs} - {"all"})
    for m in dict.fromkeys(d["method"] for d in detail):
        for c in cats:
            g = [d for d in detail if d["method"] == m and c in ("all", d["category"])]
            e = np.array([d["mean_error_px"] for d in g if d["mean_error_px"] != ""], float)
            row = dict(dataset=name, method=m, category=c, pairs=len(g), registered=len(e),
                       median_error_px=round(float(np.median(e)), 2) if len(e) else "",
                       mean_error_px=round(float(e.mean()), 2) if len(e) else "")
            for t in thresholds:
                row[f"pct_of_all_pairs_within_{t}px"] = round(100 * float((e <= t).sum()) / len(g), 1)
            row["image_width"] = width_note
            summary.append(row)
    write_csv(RES / f"registration_{name.lower()}_pairs.csv", detail)
    write_csv(RES / f"registration_{name.lower()}.csv", summary)


def coph100():
    pairs = []
    folders = sorted((DATA / "COph100/extracted").glob("*/"))
    for d in folders if FULL else folders[:QUICK_COPH_EYES]:
        items = []
        for j in sorted(d.glob("*.json")):
            jpg, pts, dup = j.with_suffix(".jpg"), {}, set()
            for s in json.loads(j.read_text())["shapes"]:
                if s["label"] in pts:
                    dup.add(s["label"])                            # 3 files repeat a label: ambiguous
                pts[s["label"]] = s["points"][0]
            if jpg.exists():
                items.append((str(jpg.relative_to(ROOT)), {k: v for k, v in pts.items() if k not in dup}))
        for (a, pa), (b, pb) in itertools.combinations(items, 2):
            k = sorted(set(pa) & set(pb))
            pairs.append((a, b, np.array([pa[i] for i in k], float), np.array([pb[i] for i in k], float), "all"))
    if not pairs:
        return print("COph100 photos missing: run download_fundus_data.py coph100 ridirp_stack, see METHOD.md")
    score_points("COph100", pairs, (5, 10), "640")


def fire(root=DATA / "FIRE", name="FIRE"):
    """Expects FIRE's published layout: Images/P01_1.jpg and Ground Truth/control_points_P01_1_2.txt."""
    pairs = []
    for t in sorted(root.rglob("control_points_*.txt")):
        pid = re.fullmatch(r"control_points_([ASP]\d+)_1_2", t.stem)
        g = np.loadtxt(t)
        a, b = (next(root.rglob(f"{pid[1]}_{i}.jpg")) for i in (1, 2))
        pairs.append((os.path.relpath(a, ROOT), os.path.relpath(b, ROOT), g[:, :2], g[:, 2:4], pid[1][0]))
    if not pairs:
        return print("FIRE is not available: skipped")
    score_points(name, pairs, (10, 25), "2912")


# ------------------------------------------------------------------ figures
def panel(img, w, h, title):
    s = min(w / img.shape[1], (h - 34) / img.shape[0])
    a = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    c = np.full((h, w, 3), 255, np.uint8)
    y, x = 34 + (h - 34 - a.shape[0]) // 2, (w - a.shape[1]) // 2
    c[y:y + a.shape[0], x:x + a.shape[1]] = a
    cv2.putText(c, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 1, cv2.LINE_AA)
    return c


def draw_matches(step):
    a, b, pa, pb = step
    h = max(a.shape[0], b.shape[0])
    c = np.zeros((h, a.shape[1] + b.shape[1], 3), np.uint8)
    c[:a.shape[0], :a.shape[1]], c[:b.shape[0], a.shape[1]:] = a, b
    c = cv2.resize(c, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    rng = np.random.default_rng(mo.SEED)
    for i in rng.permutation(len(pa))[:150]:
        col = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[rng.integers(180), 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
        cv2.line(c, tuple(int(v) for v in pa[i] * 2), tuple(int(v) for v in (pb[i] + [a.shape[1], 0]) * 2), col, 1, cv2.LINE_AA)
    return c


def figure_job(job):
    eye, n, paths = job
    cv2.setNumThreads(1)
    images = [cv2.imread(str(ROOT / p)) for p in paths[:n]]
    try:
        r = mo.build_mosaic(images, mo.Config(), keep_literal=True)
    except ValueError as e:
        return f"{eye} n={n}: no mosaic ({e})"
    name = f"MFIDDR_{eye[0]}_{eye[1]}_{n}images_wld"
    for sub in ("mosaics", "figures"):
        (RES / sub).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(RES / "mosaics" / f"{name}.png"), r.blended)
    W, H = 1920, 480
    top = np.hstack([panel(i, W // n, H, f"Input {k + 1}: {VIEWS[k + 1]}") for k, i in enumerate(images)])
    k = len(r.matches)
    mid = np.hstack([panel(draw_matches(m), W // k, 420, f"Step {i + 1}: {len(m[2])} inliers"
                           + (f" (mosaic so far + input {r.steps[i]['added'] + 1})" if i else ""))
                     for i, m in enumerate(r.matches)])
    lit = np.hstack([panel(r.unblended, W // 3, 640, "Stitched without blending"),
                     panel(r.literal, W // 3, 640, "Slide 26-30 formula to the letter"),
                     panel(r.blended, W // 3, 640, "Stitched with blending (final)")])
    lit = cv2.copyMakeBorder(lit, 0, 0, 0, W - lit.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    pad = [cv2.copyMakeBorder(x, 0, 0, 0, W - x.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for x in (top, mid)]
    cv2.imwrite(str(RES / "figures" / f"{name}.png"), np.vstack(pad + [lit]))
    return f"{name}: {len(r.transforms)}/{n} placed"


def figures():
    eyes = list(mfiddr_eyes().items())
    jobs = [(e, 4, p) for e, p in eyes] + [(e, n, p) for n in (2, 3) for e, p in eyes[:4]]
    print("\n".join(pool_map(figure_job, jobs)))


STAGES = dict(prepare=prepare, manifest=manifest, mfiddr=mfiddr, control=control, coph100=coph100, fire=fire, figures=figures)

if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a not in ("--full", "--workers") and not a.isdigit()] or list(STAGES)
    if set(names) - set(STAGES):
        sys.exit(f"unknown stage; choose from {list(STAGES)}")
    for s in names:
        print(f"\n=== {s} ===", flush=True)
        STAGES[s]()
