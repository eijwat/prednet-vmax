"""Optical flow on prediction images, and its rotation around the centre.

Lucas-Kanade as in ``legacy/optical_flow.py`` (Shi-Tomasi corners, then
pyramidal LK). The defaults are the legacy ones (legacy/config.yaml):
window_size 50, quality_level 0.3, max_corners 1000, min_distance 7,
block_size 7, max_level 2.

Rotation: for every vector at (x, y) with displacement (dx, dy), the
tangential component around the centre (cx, cy) is

    t = (dx * -(y - cy) + dy * (x - cx)) / r,   r = |(x - cx, y - cy)|

In image coordinates (y downwards) t > 0 is clockwise on screen.

Command line:

    python3 -m prednet flow PRED_DIR                      # 19y_0 -> 19y_1 (default)
    python3 -m prednet flow PRED_DIR --pair 19x:19y_0     # last input -> prediction
    python3 -m prednet flow PRED_DIR --set max_corners=200 --set quality_level=0.1

``--pair A:B`` names test_<A>.jpg and test_<B>.jpg in PRED_DIR. Results
go to PRED_DIR/flow_<A>_<B>/ (vectors.csv, flow.png, summary.yaml) unless
``--no-save``.
"""

import csv
import os

import cv2
import numpy as np
import yaml

LK_DEFAULTS = {
    "max_corners": 1000,
    "quality_level": 0.3,
    "min_distance": 7,
    "block_size": 7,
    "window_size": 50,
    "max_level": 2,
    "min_radius": 0.0,     # ignore vectors closer than this to the centre (px)
    "min_length": 0.0,     # ignore vectors shorter than this (px)
}


def read_gray(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def lucas_kanade(gray1, gray2, params=None):
    """Return an (N, 4) array of [x, y, dx, dy] from gray1 to gray2."""
    p = dict(LK_DEFAULTS, **(params or {}))
    p0 = cv2.goodFeaturesToTrack(gray1, mask=None, maxCorners=int(p["max_corners"]),
                                 qualityLevel=float(p["quality_level"]),
                                 minDistance=float(p["min_distance"]),
                                 blockSize=int(p["block_size"]))
    if p0 is None:
        return np.zeros((0, 4), np.float32)
    w = int(p["window_size"])
    p1, st, _ = cv2.calcOpticalFlowPyrLK(
        gray1, gray2, p0, None, winSize=(w, w), maxLevel=int(p["max_level"]),
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    ok = st.ravel() == 1
    old = p0.reshape(-1, 2)[ok]
    new = p1.reshape(-1, 2)[ok]
    return np.hstack([old, new - old]).astype(np.float32)


def rotation(vectors, center, min_radius=0.0, min_length=0.0):
    """Summary of the tangential (rotational) flow around ``center``."""
    v = np.asarray(vectors, np.float64).reshape(-1, 4)
    cx, cy = center
    rx, ry = v[:, 0] - cx, v[:, 1] - cy
    r = np.hypot(rx, ry)
    length = np.hypot(v[:, 2], v[:, 3])
    keep = (r > max(min_radius, 1e-9)) & (length >= min_length)
    v, rx, ry, r, length = v[keep], rx[keep], ry[keep], r[keep], length[keep]
    t = (v[:, 2] * -ry + v[:, 3] * rx) / r if len(v) else np.zeros(0)
    n = int(len(v))
    return {
        "n": n,
        "tangential_mean": float(t.mean()) if n else 0.0,   # >0 clockwise (px/frame)
        "tangential_median": float(np.median(t)) if n else 0.0,  # robust to outliers
        "tangential_abs_mean": float(np.abs(t).mean()) if n else 0.0,
        "length_mean": float(length.mean()) if n else 0.0,
        "clockwise_fraction": float((t > 0).mean()) if n else 0.0,
    }


def draw(img, vectors, scale=10.0):
    out = img.copy()
    for x, y, dx, dy in vectors:
        cv2.line(out, (int(x), int(y)), (int(x + scale * dx), int(y + scale * dy)), (0, 0, 255), 1)
        cv2.circle(out, (int(x), int(y)), 1, (0, 255, 255), -1)
    return out


def flow_pair(path1, path2, params=None, center=None, out_dir=None, scale=10.0):
    """LK flow from path1 to path2 and its rotation summary."""
    p = dict(LK_DEFAULTS, **(params or {}))
    img1, g1 = read_gray(path1)
    img2, g2 = read_gray(path2)
    vec = lucas_kanade(g1, g2, p)
    h, w = g1.shape
    c = center if center is not None else ((w - 1) / 2.0, (h - 1) / 2.0)
    summary = rotation(vec, c, p["min_radius"], p["min_length"])
    summary.update({"image1": os.path.basename(path1), "image2": os.path.basename(path2),
                    "center": [float(c[0]), float(c[1])], "params": p})
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "vectors.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["x", "y", "dx", "dy"])
            wr.writerows(vec.tolist())
        cv2.imwrite(os.path.join(out_dir, "flow.png"), draw(img2, vec, scale))
        with open(os.path.join(out_dir, "summary.yaml"), "w") as f:
            yaml.safe_dump(summary, f, sort_keys=False)
    return summary


def parse_pair(pair):
    a, b = pair.split(":")
    return a, b


def flow_dir(pred_dir, pair="19y_0:19y_1", params=None, save=True, scale=10.0):
    a, b = parse_pair(pair)
    p1 = os.path.join(pred_dir, "test_%s.jpg" % a)
    p2 = os.path.join(pred_dir, "test_%s.jpg" % b)
    out = os.path.join(pred_dir, "flow_%s_%s" % (a, b)) if save else None
    return flow_pair(p1, p2, params, out_dir=out, scale=scale)


def parse_params(sets):
    params = {}
    for s in sets or ():
        k, v = s.split("=", 1)
        if k not in LK_DEFAULTS:
            raise KeyError("Unknown flow parameter: %s (known: %s)" % (k, ", ".join(LK_DEFAULTS)))
        params[k] = yaml.safe_load(v)
    return params


def format_summary(s):
    return ("n=%d  tangential=%+.4f  median=%+.4f  |t|=%.4f  len=%.4f  cw=%.2f" %
            (s["n"], s["tangential_mean"], s["tangential_median"], s["tangential_abs_mean"],
             s["length_mean"], s["clockwise_fraction"]))


def find_predictions(root):
    """Prediction folders (``.../predictions/<ckpt>_<stimulus>``) under root."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        if os.path.basename(os.path.dirname(dirpath)) == "predictions":
            out.append(dirpath)
            dirnames[:] = []
    return out


def run_info(pred_dir):
    """(run_dir, seed, checkpoint, stimulus) of a prediction folder."""
    run_dir = os.path.dirname(os.path.dirname(pred_dir))
    ckpt, _, stim = os.path.basename(pred_dir).partition("_")
    seed = None
    cfg_path = os.path.join(run_dir, "config.yaml")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            seed = (yaml.safe_load(f) or {}).get("train", {}).get("seed")
    return run_dir, seed, ckpt, stim


SCAN_FIELDS = ["run", "seed", "checkpoint", "stimulus", "pair", "n", "tangential_mean",
               "tangential_median", "tangential_abs_mean", "length_mean", "clockwise_fraction"]


def scan(roots, pairs=("19y_0:19y_1",), params=None, save=False):
    """Flow summary of every prediction folder under ``roots`` (list of rows)."""
    rows = []
    for root in roots:
        for d in find_predictions(root):
            run_dir, seed, ckpt, stim = run_info(d)
            for pair in pairs:
                a, b = parse_pair(pair)
                if not (os.path.exists(os.path.join(d, "test_%s.jpg" % a)) and
                        os.path.exists(os.path.join(d, "test_%s.jpg" % b))):
                    continue
                s = flow_dir(d, pair, params, save=save)
                rows.append({"run": os.path.relpath(run_dir, root), "seed": seed,
                             "checkpoint": ckpt, "stimulus": stim, "pair": pair,
                             **{k: s[k] for k in SCAN_FIELDS[5:]}})
    return rows


def write_scan(rows, path):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=SCAN_FIELDS)
        wr.writeheader()
        wr.writerows(rows)
