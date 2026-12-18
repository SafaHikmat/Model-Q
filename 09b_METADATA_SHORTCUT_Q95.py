# -*- coding: utf-8 -*-
"""
Metadata-only shortcut check: BEFORE vs AFTER the JPEG conversion.

Question: can a simple model guess Au vs Tp from file information only,
without looking at the image content?
- AUC close to 0.5  -> metadata does not reveal the class (good).
- AUC far above 0.5 -> a shortcut still exists.

BEFORE = original source files (CASIA TIF/BMP/JPG, IMD2020 JPG/PNG)
AFTER  = merged dataset (all JPEG q95)

Rules:
- Train on the Train split, report on the Validation split.
- Test rows are removed first. No Test file is opened.
- Only file headers are read (size, format, JPEG tables); pixels are not used.

Feature sets:
  F1 format       : file extension only
  F2 geometry     : width, height, aspect, orientation, pixels
  F3 file size    : file bytes, bytes per pixel
  F4 jpeg tables  : JPEG quantization table means (quality clue)
  F5 all          : F1 + F2 + F3 + F4
Models: logistic regression and gradient-boosted trees (same idea as the
earlier CASIA metadata-only reference, AUC 0.854 / 0.857).
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MERGED = Path(r"D:\dataset\CASIA2_IMD2020_Q95")
MANIFEST = MERGED / "q95_manifest.csv"
OUT = Path.home() / "OneDrive" / "Pictures" / "IMD2020بري فاينل" / "09b_METADATA_SHORTCUT_Q95"
SEED = 2026
FORMATS = [".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".png"]


def header_features(path):
    """Read only the file header (no pixel decoding)."""
    size = os.path.getsize(path)
    q_luma = q_chroma = -1.0
    n_tables = 0
    with Image.open(path) as im:
        w, h = im.size
        q = getattr(im, "quantization", None)
        if q:
            n_tables = len(q)
            tabs = [q[k] for k in sorted(q)]
            q_luma = float(np.mean(tabs[0]))
            if len(tabs) > 1:
                q_chroma = float(np.mean(tabs[1]))
    return size, w, h, q_luma, q_chroma, n_tables


def build_rows(rows, which):
    feats = []
    for i, r in enumerate(rows, 1):
        path = Path(r["source_path"]) if which == "before" else MERGED / r["image_path"]
        ext = path.suffix.lower()
        size, w, h, ql, qc, nt = header_features(path)
        px = w * h
        feats.append({
            "split": r["split"], "source": r["source"], "label": int(r["label"]),
            "file": path.name, "ext": ext,
            "width": w, "height": h, "aspect": w / h, "landscape": int(w >= h),
            "log_pixels": np.log(px), "log_bytes": np.log(size + 1),
            "bytes_per_pixel": size / px,
            "q_luma": ql, "q_chroma": qc, "n_qtables": nt,
        })
        if i % 2000 == 0:
            print(f"    {which}: {i}/{len(rows)}")
    return feats


def matrix(feats, fset):
    X = []
    for f in feats:
        v = []
        if fset in ("F1", "F5"):
            v += [int(f["ext"] == e) for e in FORMATS]
        if fset in ("F2", "F5"):
            v += [np.log(f["width"]), np.log(f["height"]), f["aspect"], f["landscape"], f["log_pixels"]]
        if fset in ("F3", "F5"):
            v += [f["log_bytes"], f["bytes_per_pixel"]]
        if fset in ("F4", "F5"):
            v += [f["q_luma"], f["q_chroma"], f["n_qtables"]]
        X.append(v)
    return np.asarray(X, dtype=np.float64)


def evaluate(train, val, fset):
    Xtr, Xva = matrix(train, fset), matrix(val, fset)
    ytr = np.array([f["label"] for f in train])
    yva = np.array([f["label"] for f in val])
    if Xtr.size == 0 or np.all(Xtr.std(axis=0) == 0):
        return {}
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "trees": HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced"),
    }
    out = {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        ptr = m.predict_proba(Xtr)[:, 1]
        pva = m.predict_proba(Xva)[:, 1]
        # threshold chosen on Train (best balanced accuracy), frozen for Validation
        grid = np.unique(np.quantile(ptr, np.linspace(0, 1, 201)))
        thr = max(grid, key=lambda t: balanced_accuracy_score(ytr, ptr >= t))
        res = {"val_auc": roc_auc_score(yva, pva),
               "val_bal_acc": balanced_accuracy_score(yva, pva >= thr)}
        for src in ("CASIA", "IMD2020"):
            idx = np.array([f["source"] == src for f in val])
            if len(set(yva[idx])) == 2:
                res[f"val_auc_{src}"] = roc_auc_score(yva[idx], pva[idx])
        out[name] = res
    return out


def main():
    t0 = time.time()
    if not MANIFEST.is_file():
        sys.exit(f"Manifest not found: {MANIFEST}")
    with open(MANIFEST, encoding="utf-8", newline="") as fh:
        all_rows = list(csv.DictReader(fh))
    rows = [r for r in all_rows if r["split"] in ("train", "validation")]
    n_test = len(all_rows) - len(rows)
    print(f"Rows: {len(all_rows)} | Test rows removed before reading: {n_test} | used: {len(rows)}")
    print("Test files opened: 0")

    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for which in ("before", "after"):
        print(f"\nReading headers ({which}) ...")
        feats = build_rows(rows, which)
        with open(OUT / f"features_{which}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(feats[0].keys()))
            w.writeheader()
            w.writerows(feats)
        train = [f for f in feats if f["split"] == "train"]
        val = [f for f in feats if f["split"] == "validation"]
        results[which] = {fs: evaluate(train, val, fs) for fs in ("F1", "F2", "F3", "F4", "F5")}

    names = {"F1": "format", "F2": "geometry", "F3": "file size",
             "F4": "jpeg tables", "F5": "all"}
    lines = []
    lines.append("METADATA-ONLY SHORTCUT CHECK (Validation, Test not used)")
    lines.append("AUC 0.5 = no shortcut. Threshold for balanced accuracy chosen on Train.")
    lines.append("")
    lines.append(f"{'features':14s}{'model':10s}{'AUC before':>11s}{'AUC after':>10s}"
                 f"{'BalAcc after':>13s}{'CASIA after':>12s}{'IMD after':>10s}")
    for fs in ("F1", "F2", "F3", "F4", "F5"):
        for m in ("logistic", "trees"):
            b = results["before"][fs].get(m, {})
            a = results["after"][fs].get(m, {})
            def g(d, k):
                return f"{d[k]:.3f}" if k in d else "  -  "
            lines.append(f"{names[fs]:14s}{m:10s}{g(b, 'val_auc'):>11s}{g(a, 'val_auc'):>10s}"
                         f"{g(a, 'val_bal_acc'):>13s}{g(a, 'val_auc_CASIA'):>12s}{g(a, 'val_auc_IMD2020'):>10s}")
    lines.append("")
    lines.append("'-' = feature set has no variation (e.g. format after conversion: all .jpg).")
    lines.append(f"Time: {(time.time() - t0) / 60:.1f} min")
    text = "\n".join(lines)
    print("\n" + text)
    (OUT / "metadata_shortcut_report.txt").write_text(text, encoding="utf-8")
    with open(OUT / "metadata_shortcut_results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print("Saved to:", OUT)


if __name__ == "__main__":
    main()
