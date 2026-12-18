# -*- coding: utf-8 -*-
"""
Merge CASIA v2 + IMD2020 into one dataset with Au / Tp / GT folders,
inside each frozen split (train / validation / test).

THESIS NOTES (keep for Chapter 3):
- Supervisor's request: merge authentic with authentic and tampered with
  tampered, to give the model more and more varied data.
- Merging is done INSIDE each split. We reuse the frozen leakage-free
  splits and never re-split, so an original photo and its tampered copies
  stay in the same split.
    CASIA split : D:\\dataset\\CASIA_Split_Original_v2 (protocol
                  CASIA_ORIGINAL_RESOLUTION_EXPERIMENT_V2, native resolution)
    IMD2020 split: Pictures\\IMD2020فاينل\\01_SPLIT\\reports (train/val/test.csv)
- All non-JPEG images -> JPEG: all CASIA TIF files are tampered, CASIA BMP
  files are authentic only, and IMD2020 PNG files are tampered only, so the
  model could learn the file format (shortcut). Every TIF, BMP and PNG
  image is converted with Pillow: convert("RGB"), JPEG quality 95,
  subsampling 0 (4:4:4). Size is not changed, so masks still match.
  Expected: CASIA TIF 2,986 + CASIA BMP 54 + IMD2020 PNG 197 = 3,237.
- JPEG images and all masks are copied byte-for-byte (no re-encoding).
- Group ID is kept for every image (CASIA canonical_ids, IMD2020
  merged_group) and checked for leakage across splits.
- Nothing in the source folders is changed.

Run with DRY_RUN = True first (checks and counts only, nothing written).
"""
import csv
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

DRY_RUN = False  # change to False after checking the printed table

JPEG_QUALITY = 95
JPEG_SUBSAMPLING = 0  # 4:4:4
JPEG_EXT = (".jpg", ".jpeg")
EXPECTED_CONVERT = {("CASIA", ".tif"): 2986, ("CASIA", ".bmp"): 54,
                    ("IMD2020", ".png"): 197}

CASIA_ROOT = Path(r"D:\dataset\CASIA_Split_Original_v2")
CASIA_MANIFEST = CASIA_ROOT / "materialized_manifest_original.csv"

IMD_ROOT = Path(r"D:\dataset\IMD2020")
IMD_SPLIT_DIR = Path.home() / "OneDrive" / "Pictures" / "IMD2020فاينل" / "01_SPLIT" / "reports"
IMD_SPLIT_FILES = {"train": "train.csv", "validation": "val.csv", "test": "test.csv"}

OUT = Path(r"D:\dataset\CASIA2_IMD2020_Merged")
SPLITS = ("train", "validation", "test")

# Numbers we expect from the frozen splits (stop if different)
EXPECTED = {
    ("CASIA", "train", "Au"): 5328, ("CASIA", "train", "Tp"): 3509,
    ("CASIA", "validation", "Au"): 656, ("CASIA", "validation", "Tp"): 479,
    ("CASIA", "test", "Au"): 1507, ("CASIA", "test", "Tp"): 906,
    ("IMD2020", "train", "Au"): 291, ("IMD2020", "train", "Tp"): 1420,
    ("IMD2020", "validation", "Au"): 41, ("IMD2020", "validation", "Tp"): 192,
    ("IMD2020", "test", "Au"): 82, ("IMD2020", "test", "Tp"): 398,
}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def build_plan():
    plan = []

    # ---- CASIA v2 (native resolution, frozen split) ----
    for r in read_csv(CASIA_MANIFEST):
        split = r["split"]
        cls = r["class"]
        src_img = CASIA_ROOT / Path(r["image_path"])
        is_tif = r["format"].lower() not in JPEG_EXT
        new_name = Path(r["filename"]).stem + ".jpg" if is_tif else r["filename"]
        item = {
            "source": "CASIA", "split": split, "class": cls,
            "label": 0 if cls == "Au" else 1,
            "group_id": "CASIA:" + r["canonical_ids"],
            "tamper_type": r["tamper_type"],
            "src_image": src_img, "src_mask": None,
            "dst_image": OUT / split / cls / new_name, "dst_mask": None,
            "orig_format": r["format"].lower(), "convert": is_tif,
            "width": int(r["original_width"]), "height": int(r["original_height"]),
        }
        if cls == "Tp":
            item["src_mask"] = CASIA_ROOT / Path(r["mask_path"])
            item["dst_mask"] = OUT / split / "GT" / (Path(new_name).stem + "_gt.png")
        plan.append(item)

    # ---- IMD2020 (frozen split by original-photo group) ----
    for split, fname in IMD_SPLIT_FILES.items():
        for r in read_csv(IMD_SPLIT_DIR / fname):
            rel = Path(r["image"].replace("\\", "/"))
            group = r["group"]
            cls = "Au" if r["label"] == "0" else "Tp"
            new_stem = f"IMD_{group}__{rel.stem}"
            conv = rel.suffix.lower() not in JPEG_EXT
            out_ext = ".jpg" if conv else rel.suffix.lower()
            item = {
                "source": "IMD2020", "split": split, "class": cls,
                "label": int(r["label"]),
                "group_id": "IMD:" + r["merged_group"],
                "tamper_type": "Authentic" if cls == "Au" else "Real-life",
                "src_image": IMD_ROOT / rel, "src_mask": None,
                "dst_image": OUT / split / cls / (new_stem + out_ext),
                "dst_mask": None,
                "orig_format": rel.suffix.lower(), "convert": conv,
                "width": int(r["width"]), "height": int(r["height"]),
            }
            if cls == "Tp":
                m = Path(r["mask"].replace("\\", "/"))
                item["src_mask"] = IMD_ROOT / m
                item["dst_mask"] = OUT / split / "GT" / (new_stem + "_gt.png")
            plan.append(item)
    return plan


def check_plan(plan):
    problems = []
    counts = Counter((p["source"], p["split"], p["class"]) for p in plan)
    for key, n in EXPECTED.items():
        if counts[key] != n:
            problems.append(f"count {key}: expected {n}, found {counts[key]}")

    # leakage: one group must be in one split only
    group_splits = defaultdict(set)
    for p in plan:
        group_splits[p["group_id"]].add(p["split"])
    # CASIA canonical_ids can hold several IDs (donor|target); check each ID
    id_splits = defaultdict(set)
    for p in plan:
        src, ids = p["group_id"].split(":", 1)
        for one in ids.split("|"):
            id_splits[src + ":" + one].add(p["split"])
    leak_groups = [g for g, s in group_splits.items() if len(s) > 1 and g.startswith("IMD:")]
    leak_ids = [g for g, s in id_splits.items() if len(s) > 1 and g.startswith("IMD:")]
    if leak_groups or leak_ids:
        problems.append(f"IMD2020 leakage: {len(leak_groups)} groups, {len(leak_ids)} ids")
    casia_multi = sum(1 for g, s in id_splits.items() if len(s) > 1 and g.startswith("CASIA:"))

    # missing source files
    missing = 0
    for p in plan:
        for k in ("src_image", "src_mask"):
            if p[k] is not None and not p[k].is_file():
                missing += 1
                if missing <= 10:
                    problems.append(f"missing file: {p[k]}")
    if missing > 10:
        problems.append(f"... {missing} missing files in total")

    # duplicate output names
    outs = [p["dst_image"] for p in plan] + [p["dst_mask"] for p in plan if p["dst_mask"]]
    if len(outs) != len(set(str(o).lower() for o in outs)):
        problems.append("duplicate output names")
    conv = Counter((p["source"], p["orig_format"]) for p in plan if p["convert"])
    for key, n in EXPECTED_CONVERT.items():
        if conv[key] != n:
            problems.append(f"convert {key}: expected {n}, found {conv[key]}")
    extra = set(conv) - set(EXPECTED_CONVERT)
    if extra:
        problems.append(f"unexpected formats to convert: {extra}")
    if any(p["dst_image"].suffix != ".jpg" for p in plan):
        problems.append("some output images are not .jpg")
    return counts, problems, casia_multi


def print_table(counts):
    print(f"{'split':12s}{'class':6s}{'CASIA':>8s}{'IMD2020':>9s}{'Total':>8s}")
    tot = Counter()
    for s in SPLITS:
        for c in ("Au", "Tp"):
            a, b = counts[("CASIA", s, c)], counts[("IMD2020", s, c)]
            tot[c] += a + b
            print(f"{s:12s}{c:6s}{a:8d}{b:9d}{a + b:8d}")
    print(f"{'ALL':12s}{'Au':6s}{'':17s}{tot['Au']:8d}")
    print(f"{'ALL':12s}{'Tp':6s}{'':17s}{tot['Tp']:8d}")
    print(f"{'ALL':12s}{'':6s}{'':17s}{tot['Au'] + tot['Tp']:8d}")


def main():
    if OUT.exists() and not DRY_RUN:
        sys.exit(f"Output already exists, stopping (no overwrite): {OUT}")

    plan = build_plan()
    counts, problems, casia_multi = check_plan(plan)
    n_conv = sum(p["convert"] for p in plan)
    fmt_after = Counter((p["class"], p["dst_image"].suffix) for p in plan)

    print("=" * 60)
    print("MERGE CASIA v2 + IMD2020 (all images -> JPEG)", "(DRY RUN, nothing written)" if DRY_RUN else "")
    print("=" * 60)
    print_table(counts)
    print("-" * 60)
    print(f"Images to convert to JPG (q{JPEG_QUALITY}, 4:4:4): {n_conv}")
    for k, n in sorted(Counter((p["source"], p["orig_format"]) for p in plan if p["convert"]).items()):
        print(f"  {k[0]:8s} {k[1]:5s} {n}")
    print("Formats after merge (class, ext):")
    for k, n in sorted(fmt_after.items()):
        print(f"  {k[0]} {k[1]:5s} {n}")
    print(f"CASIA IDs shared across splits (donor IDs, allowed by frozen protocol): {casia_multi}")
    print(f"Problems: {len(problems)}")
    for p in problems:
        print("  -", p)

    if DRY_RUN:
        print("\nCheck the table. If correct, set DRY_RUN = False and run again.")
        return
    if problems:
        sys.exit("Problems found. Nothing written.")

    for s in SPLITS:
        for sub in ("Au", "Tp", "GT"):
            (OUT / s / sub).mkdir(parents=True, exist_ok=False)

    rows = []
    for i, p in enumerate(plan, 1):
        if p["convert"]:
            with Image.open(p["src_image"]) as im:
                size_before = im.size
                im.convert("RGB").save(p["dst_image"], "JPEG",
                                       quality=JPEG_QUALITY, subsampling=JPEG_SUBSAMPLING)
            with Image.open(p["dst_image"]) as im2:
                im2.load()
                if im2.size != size_before:
                    sys.exit(f"Size changed after conversion: {p['src_image']}")
        else:
            shutil.copy2(p["src_image"], p["dst_image"])
            if p["src_image"].stat().st_size != p["dst_image"].stat().st_size:
                sys.exit(f"Size mismatch after copy: {p['src_image']}")

        mask_binary = ""
        if p["src_mask"] is not None:
            shutil.copy2(p["src_mask"], p["dst_mask"])
            with Image.open(p["dst_image"]) as im, Image.open(p["dst_mask"]) as mk:
                if im.size != mk.size:
                    sys.exit(f"Image/mask size mismatch: {p['dst_image']}")
                vals = np.unique(np.asarray(mk.convert("L")))
                mask_binary = str(set(vals.tolist()) <= {0, 255})

        rows.append([
            p["split"], p["source"], p["group_id"], p["class"], p["label"],
            p["tamper_type"], p["dst_image"].name,
            str(p["dst_image"].relative_to(OUT)),
            str(p["dst_mask"].relative_to(OUT)) if p["dst_mask"] else "",
            str(p["src_image"]), p["orig_format"],
            f"{p['orig_format'][1:].upper()}->JPG q95 4:4:4" if p["convert"] else "byte copy",
            p["width"], p["height"], mask_binary,
        ])
        if i % 1000 == 0:
            print(f"  {i}/{len(plan)}")

    with open(OUT / "merged_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "source", "group_id", "class", "label", "tamper_type",
                    "filename", "image_path", "mask_path", "source_path",
                    "original_format", "processing", "width", "height", "mask_is_binary"])
        w.writerows(rows)

    nonbin = sum(1 for r in rows if r[-1] == "False")
    with open(OUT / "merge_report.txt", "w", encoding="utf-8") as fh:
        fh.write("CASIA v2 + IMD2020 merge\n")
        fh.write(f"Images converted to JPEG: {n_conv} (JPEG q{JPEG_QUALITY}, subsampling 4:4:4)\n")
        fh.write(f"Total images: {len(rows)}\n")
        fh.write(f"Masks not strictly 0/255: {nonbin}\n")
        for k, n in sorted(counts.items()):
            fh.write(f"{k}: {n}\n")

    print("\nDone.")
    print("Merged dataset :", OUT)
    print("Manifest       :", OUT / "merged_manifest.csv")
    print(f"Masks not strictly 0/255: {nonbin}")


if __name__ == "__main__":
    main()
