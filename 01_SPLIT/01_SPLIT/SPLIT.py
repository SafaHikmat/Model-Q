# SPLIT.py  -  IMD2020 leakage-free 70/10/20 split, grouped by original photo folder
# Leakage protection:
#   1) every folder (original photo + all its tampered versions + masks) stays in ONE split
#   2) folders whose authentic images are exact duplicates (MD5) or near-duplicates
#      (dHash Hamming distance <= HAMMING_MAX) are merged into one group before splitting
#   3) final assertions: no folder, no merged group, no duplicate original in two splits
# Read-only on the dataset. Writes CSV lists + JSON summary only.
# Run in Python IDLE with F5.
# Folder layout: this program + its own reports live together:
#   01_SPLIT\SPLIT.py
#   01_SPLIT\reports\  (train/val/test.csv, split_summary.json, near_duplicates.csv, split_report.txt)

import csv, json, random, hashlib, datetime
from pathlib import Path
from PIL import Image

# ---------------- settings ----------------
DATA_ROOT   = Path(r"D:\dataset\IMD2020")
OUT_DIR     = Path(__file__).resolve().parent / "reports"   # reports next to this program
SEED        = 2026
CHUNK       = ["train"] * 7 + ["val"] * 1 + ["test"] * 2   # 70/10/20 per 10 groups
HAMMING_MAX = 6          # out of 64 bits; <= this counts as near-duplicate
IMG_EXT     = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
Image.MAX_IMAGE_PIXELS = None
# ------------------------------------------


def img_size(p):
    with Image.open(p) as im:          # header only, fast
        return im.size                 # (width, height)


def rel(p):
    return str(p.relative_to(DATA_ROOT))


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dhash(p, size=8):
    with Image.open(p) as im:
        im.draft("L", (size * 8, size * 8))      # fast decode for big JPEGs
        g = im.convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(g.tobytes())          # grayscale pixel values
    bits = 0
    for r in range(size):
        for c in range(size):
            i = r * (size + 1) + c
            bits = (bits << 1) | (1 if px[i] > px[i + 1] else 0)
    return bits


def scan_folder(folder, errors):
    files = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXT]
    is_mask = lambda f: f.stem.lower().endswith("_mask")
    masks    = {f.stem.lower()[:-5]: f for f in files if is_mask(f)}
    origs    = [f for f in files if "_orig" in f.stem.lower() and not is_mask(f)]
    tampered = [f for f in files if f not in origs and not is_mask(f)]

    if len(origs) != 1:
        errors.append(f"{folder.name}: found {len(origs)} authentic (_orig) images, expected 1")

    rows = []
    for f in origs:
        w, h = img_size(f)
        rows.append(dict(group=folder.name, label=0, image=rel(f), mask="", width=w, height=h))

    used = set()
    for f in sorted(tampered):
        key = f.stem.lower()
        m = masks.get(key)
        if m is None:
            errors.append(f"{folder.name}: tampered without mask -> {f.name}")
            continue
        used.add(key)
        w, h = img_size(f)
        mw, mh = img_size(m)
        if (w, h) != (mw, mh):
            errors.append(f"{folder.name}: size mismatch {f.name} {w}x{h} vs mask {mw}x{mh}")
        rows.append(dict(group=folder.name, label=1, image=rel(f), mask=rel(m), width=w, height=h))

    for key, m in masks.items():
        if key not in used:
            errors.append(f"{folder.name}: mask without image -> {m.name}")
    return rows, (origs[0] if len(origs) == 1 else None)


LOG = []
def log(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    LOG.append(line)


def save_report():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "split_report.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if (OUT_DIR / "train.csv").exists():
        log("STOP: split already exists in", OUT_DIR)
        log("Rename the old 'reports' folder yourself (e.g. reports_old_v1) if you really want a new split.")
        return

    log("SPLIT.py run:", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    log("Dataset:", DATA_ROOT)
    log("Reports:", OUT_DIR)
    folders = sorted([d for d in DATA_ROOT.iterdir() if d.is_dir()], key=lambda d: d.name)
    loose = [f.name for f in DATA_ROOT.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXT]
    if loose:
        log(f"WARNING: {len(loose)} image files directly in root are ignored")

    # ---- 1) scan and validate ----
    log(f"Scanning {len(folders)} folders ...")
    errors, groups, orig_of = [], {}, {}
    for i, d in enumerate(folders, 1):
        groups[d.name], orig_of[d.name] = scan_folder(d, errors)
        if i % 50 == 0:
            log(f"  {i}/{len(folders)}")
    if errors:
        log(f"\nSTOP: {len(errors)} problems found, nothing written:")
        for e in errors:
            log("  ", e)
        save_report()
        return
    names = sorted(groups)

    # ---- 2) duplicate / near-duplicate check on authentic images ----
    log("\nHashing authentic images (MD5 + dHash) ...")
    md5s, dh = {}, {}
    for i, g in enumerate(names, 1):
        md5s[g] = md5_file(orig_of[g])
        dh[g] = dhash(orig_of[g])
        if i % 50 == 0:
            log(f"  {i}/{len(names)}")

    parent = {g: g for g in names}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    dup_pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            dist = bin(dh[a] ^ dh[b]).count("1")
            exact = md5s[a] == md5s[b]
            if exact or dist <= HAMMING_MAX:
                dup_pairs.append(dict(folder_a=a, folder_b=b, exact_md5=exact, hamming=dist,
                                      image_a=rel(orig_of[a]), image_b=rel(orig_of[b])))
                union(a, b)

    merged = {}
    for g in names:
        merged.setdefault(find(g), []).append(g)
    log(f"Near/exact duplicate pairs: {len(dup_pairs)}")
    log(f"Groups after merging: {len(merged)} (from {len(names)} folders)")

    # ---- 3) stratified grouped split on merged groups ----
    # sort groups by number of tampered images (random tie-break); each block of
    # 10 groups gets 7 train / 1 val / 2 test in random order; leftover -> train.
    rng = random.Random(SEED)
    roots = sorted(merged)
    tie = {r: rng.random() for r in roots}
    n_tp = {r: sum(row["label"] for g in merged[r] for row in groups[g]) for r in roots}
    order = sorted(roots, key=lambda r: (n_tp[r], tie[r]))

    assign_root = {}
    full = len(order) // 10 * 10
    for s in range(0, full, 10):
        labels = CHUNK[:]
        rng.shuffle(labels)
        for r, lab in zip(order[s:s + 10], labels):
            assign_root[r] = lab
    for r in order[full:]:
        assign_root[r] = "train"
    assign = {g: assign_root[find(g)] for g in names}

    # ---- 4) leakage assertions ----
    keys = ("train", "val", "test")
    sets = {k: {g for g in names if assign[g] == k} for k in keys}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (sets[a] & sets[b]), f"folder leak {a}/{b}"
        assert not ({find(g) for g in sets[a]} & {find(g) for g in sets[b]}), f"group leak {a}/{b}"
        assert not ({md5s[g] for g in sets[a]} & {md5s[g] for g in sets[b]}), f"duplicate original {a}/{b}"
    for p in dup_pairs:
        assert assign[p["folder_a"]] == assign[p["folder_b"]], "near-duplicate pair split apart"
    all_imgs = [r["image"] for g in names for r in groups[g]]
    assert len(all_imgs) == len(set(all_imgs)), "same image listed twice"

    # ---- 5) write outputs ----
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["split", "merged_group", "group", "label", "image", "mask", "width", "height"]
    summary = {"dataset_root": str(DATA_ROOT), "seed": SEED, "hamming_max": HAMMING_MAX,
               "method": "grouped by original-photo folder; folders with exact/near-duplicate "
                         "authentic images merged; stratified by #tampered per group; "
                         "blocks of 10 groups -> 7/1/2; leftover groups -> train",
               "folders": len(names), "merged_groups": len(merged),
               "duplicate_pairs": len(dup_pairs), "splits": {}}
    total_imgs = len(all_imgs)

    log("\nsplit   folders  authentic  tampered   images   % images")
    for k in keys:
        rows = [dict(split=k, merged_group=find(g), **r) for g in sorted(sets[k]) for r in groups[g]]
        p = OUT_DIR / f"{k}.csv"
        with open(p, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        au = sum(1 for r in rows if r["label"] == 0)
        tp = len(rows) - au
        summary["splits"][k] = {"folders": len(sets[k]), "authentic": au, "tampered": tp,
                                "images": len(rows), "sha256": sha256(p),
                                "groups": sorted(sets[k])}
        log(f"{k:6s} {len(sets[k]):8d} {au:10d} {tp:9d} {len(rows):8d} {100*len(rows)/total_imgs:9.1f}")
    log(f"{'total':6s} {len(names):8d} {'':10s} {'':9s} {total_imgs:8d}")

    with open(OUT_DIR / "near_duplicates.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["folder_a", "folder_b", "exact_md5", "hamming",
                                           "image_a", "image_b"])
        w.writeheader()
        w.writerows(dup_pairs)
    with open(OUT_DIR / "split_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    log("\nLeakage check: OK")
    log("  - no folder in two splits")
    log("  - no merged (duplicate) group in two splits")
    log("  - no identical original image in two splits")
    log("Saved to:", OUT_DIR)
    save_report()


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        log("\nSTOP: leakage assertion failed ->", e)
        save_report()
        raise
