# -*- coding: utf-8 -*-
"""
Step 3c: re-save ALL images (Au and Tp, CASIA and IMD2020) through ONE
identical path, so every file has the same JPEG quantization table.

THESIS NOTES:
- Reason: the metadata check (09_METADATA_SHORTCUT) showed that JPEG
  quantization tables still reveal the class in CASIA (AUC 0.999).
  CASIA authentic and tampered images were saved with different JPEG
  tables. This existed before our conversion (AUC 0.970).
- Each image is read from its ORIGINAL source file (not from the step-2
  output), so every image is saved by us exactly once:
      Pillow open -> convert("RGB") -> JPEG quality 95, subsampling 4:4:4
- Masks are copied byte-for-byte from the step-2 merged folder
  (CASIA2_IMD2020_Merged, including the 5 fixed IMD2020 masks).
- Splits, file names and folder layout are the same as step 2.
- Checks: image size unchanged, image size == mask size, every output
  has the same quantization table, PSNR on a Validation sample.
- Nothing in the source folders or in the step-2 folder is changed.

DRY_RUN = True: only the PSNR check on a Validation sample (in memory)
and the counts. Nothing is written.
"""
import csv
import io
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

DRY_RUN = False  # change to False after checking the PSNR table

QUALITY = 95
SUBSAMPLING = 0  # 4:4:4
SEED = 2026
N_PSNR = 200  # Validation images for the PSNR check

STEP2 = Path(r"D:\dataset\CASIA2_IMD2020_Merged")
MANIFEST_IN = STEP2 / "merged_manifest.csv"
OUT = Path(r"D:\dataset\CASIA2_IMD2020_Q95")
SPLITS = ("train", "validation", "test")


def save_q95(src, dst=None):
    """Open the original file, return (size, encoded bytes or None)."""
    with Image.open(src) as im:
        size = im.size
        rgb = im.convert("RGB")
    if dst is None:
        buf = io.BytesIO()
        rgb.save(buf, "JPEG", quality=QUALITY, subsampling=SUBSAMPLING)
        return size, rgb, buf.getvalue()
    rgb.save(dst, "JPEG", quality=QUALITY, subsampling=SUBSAMPLING)
    return size, rgb, None


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def qtable_key(path_or_bytes):
    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes
    with Image.open(src) as im:
        q = im.quantization
        return tuple(tuple(q[k]) for k in sorted(q))


def psnr_check(rows):
    val = [r for r in rows if r["split"] == "validation"]
    rng = random.Random(SEED)
    sample = rng.sample(val, min(N_PSNR, len(val)))
    res = []
    for r in sample:
        size, rgb, data = save_q95(Path(r["source_path"]))
        with Image.open(io.BytesIO(data)) as im2:
            new = np.asarray(im2.convert("RGB"))
        res.append((r["source"], r["class"], psnr(np.asarray(rgb), new)))
    print(f"PSNR check: {len(res)} Validation images (seed {SEED}), original vs re-saved q{QUALITY}")
    print(f"{'group':16s}{'n':>5s}{'mean dB':>9s}{'min dB':>8s}{'<40 dB':>8s}")
    groups = [("all", lambda s, c: True)] + [
        (f"{s} {c}", (lambda s0, c0: lambda s, c: s == s0 and c == c0)(s, c))
        for s in ("CASIA", "IMD2020") for c in ("Au", "Tp")]
    for name, f in groups:
        v = [p for s, c, p in res if f(s, c) and np.isfinite(p)]
        if v:
            print(f"{name:16s}{len(v):5d}{np.mean(v):9.2f}{np.min(v):8.2f}{sum(x < 40 for x in v):8d}")
    return res


def main():
    with open(MANIFEST_IN, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
        fields = list(rows[0].keys())

    counts = Counter((r["split"], r["class"]) for r in rows)
    print("=" * 60)
    print(f"RE-SAVE ALL IMAGES AS JPEG q{QUALITY} 4:4:4", "(DRY RUN)" if DRY_RUN else "")
    print("=" * 60)
    for s in SPLITS:
        print(f"  {s:11s} Au {counts[(s, 'Au')]:5d}   Tp {counts[(s, 'Tp')]:5d}")
    print(f"  total {len(rows)}")
    missing = [r["source_path"] for r in rows if not Path(r["source_path"]).is_file()]
    print(f"Missing source files: {len(missing)}")
    if missing:
        for m in missing[:10]:
            print("  -", m)
        sys.exit("Stop: missing source files.")
    print()
    psnr_check(rows)

    if DRY_RUN:
        print("\nIf PSNR looks fine (mean above ~40 dB), set DRY_RUN = False and run again.")
        return
    if OUT.exists():
        sys.exit(f"Output already exists, stopping (no overwrite): {OUT}")

    for s in SPLITS:
        for sub in ("Au", "Tp", "GT"):
            (OUT / s / sub).mkdir(parents=True, exist_ok=False)

    ref_table = None
    new_rows = []
    for i, r in enumerate(rows, 1):
        dst = OUT / r["image_path"]
        size, _, _ = save_q95(Path(r["source_path"]), dst)
        with Image.open(dst) as im2:
            im2.load()
            if im2.size != size:
                sys.exit(f"Size changed: {r['source_path']}")
        key = qtable_key(dst)
        if ref_table is None:
            ref_table = key
        elif key != ref_table:
            sys.exit(f"Different quantization table: {dst}")
        if r["mask_path"]:
            mdst = OUT / r["mask_path"]
            shutil.copy2(STEP2 / r["mask_path"], mdst)
            with Image.open(mdst) as mk:
                if mk.size != size:
                    sys.exit(f"Image/mask size mismatch: {dst}")
        r = dict(r)
        r["processing"] = f"from original source: JPEG q{QUALITY} 4:4:4 (identical path)"
        new_rows.append(r)
        if i % 1000 == 0:
            print(f"  {i}/{len(rows)}")

    with open(OUT / "q95_manifest.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(new_rows)
    with open(OUT / "q95_report.txt", "w", encoding="utf-8") as fh:
        fh.write(f"All {len(new_rows)} images re-saved from original sources as JPEG "
                 f"q{QUALITY}, subsampling 4:4:4, Pillow {Image.__version__}.\n")
        fh.write("All outputs share one quantization table: True\n")
        fh.write("Masks copied byte-for-byte from CASIA2_IMD2020_Merged.\n")

    print("\nDone.")
    print("All images share one quantization table: True")
    print("New dataset :", OUT)
    print("Manifest    :", OUT / "q95_manifest.csv")


if __name__ == "__main__":
    main()
