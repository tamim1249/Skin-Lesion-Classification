# ============================================================================
# RoFD research code
# Source: uploaded notebook cell 0
# Purpose: Dataset inspection / environment audit
# NOTE: This file preserves the original experiment code; see repository
# README.md for the intended Kaggle execution order and runtime requirements.
# ============================================================================
# ================== STEP 2.5: DATASET INSPECTION (single cell, no training) ==================
import os, sys, hashlib, random, collections, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from PIL import Image
random.seed(42); np.random.seed(42)
ROOT = "/kaggle/input"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SUMMARY = {}
def hr(t): print("\n" + "=" * 90 + f"\n{t}\n" + "=" * 90)
def ds_of(p): return p.split(os.sep)[3] if len(p.split(os.sep)) > 3 else "?"
def md5(p, block=1 << 20):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(block), b""): h.update(b)
    return h.hexdigest()

# ---------- 1. Environment ----------
hr("1. ENVIRONMENT")
print("Python", sys.version.split()[0], "| CPU cores:", os.cpu_count())
try:
    import torch
    print("PyTorch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
    for i in range(torch.cuda.device_count()):
        pr = torch.cuda.get_device_properties(i); print(f"  GPU{i}: {pr.name}, {pr.total_memory/1e9:.1f} GB")
except Exception as e: print("torch error:", e)
for m in ["torchvision", "timm", "albumentations", "cv2", "sklearn"]:
    try: mod = __import__(m); print(f"{m}: {getattr(mod, '__version__', '?')}")
    except Exception: print(f"{m}: NOT INSTALLED")

# ---------- 2. Directory tree ----------
hr("2. DIRECTORY TREE of /kaggle/input (depth <= 3)")
all_files, printed = [], 0
for dp, dn, fn in os.walk(ROOT):
    dn.sort()
    depth = dp[len(ROOT):].count(os.sep)
    if depth <= 3 and printed < 80:
        ext = collections.Counter(os.path.splitext(f)[1].lower() for f in fn)
        print("  " * depth + (os.path.basename(dp) or "input") + "/", f"[{len(fn)} files]", dict(ext.most_common(4)) if fn else "")
        printed += 1
    all_files += [os.path.join(dp, f) for f in fn]
print("Total files:", len(all_files))
imgs = [p for p in all_files if os.path.splitext(p)[1].lower() in IMG_EXT]
stem2paths = collections.defaultdict(list)
for p in imgs: stem2paths[os.path.splitext(os.path.basename(p))[0]].append(p)
print("Image files:", len(imgs), "| unique image names:", len(stem2paths),
      "| names stored more than once (duplicate copies/folders):", sum(len(v) > 1 for v in stem2paths.values()))
print("Images per dataset:", dict(collections.Counter(ds_of(p) for p in imgs)))

# ---------- 3. CSV files ----------
hr("3. CSV / METADATA FILES")
tables = {}
for p in sorted(x for x in all_files if x.lower().endswith(".csv")):
    try: df = pd.read_csv(p, low_memory=False)
    except Exception as e: print(f"\n[ERROR] {p}: {e}"); continue
    tables[p] = df
    print(f"\n--- {p}\nshape={df.shape}")
    if df.shape[1] > 40:
        print("wide table (likely pixel CSV) -> first 8 columns:", list(df.columns[:8])); continue
    print("columns/dtypes:", {c: str(t) for c, t in df.dtypes.items()})
    miss = df.isna().sum(); miss = miss[miss > 0]
    print("missing values:", miss.to_dict() if len(miss) else "none")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.head(3).to_string())

def find_table(required, forbidden=()):
    for p, df in tables.items():
        cols = set(df.columns)
        if set(required) <= cols and not (set(forbidden) & cols): return p, df
    return None, None

# ---------- 4. HAM10000 ----------
hr("4. HAM10000 (main dataset)")
ham_p, ham = find_table({"lesion_id", "image_id", "dx"})
ham_ids = set()
if ham is None: print("HAM10000 metadata NOT found (need columns lesion_id, image_id, dx).")
else:
    print("metadata file:", ham_p, "| rows:", len(ham))
    vc = ham["dx"].value_counts()
    print("\nClass distribution (dx):\n", pd.DataFrame({"n": vc, "%": (100 * vc / len(ham)).round(2)}).to_string())
    per_les = ham.groupby("lesion_id")["image_id"].count()
    print(f"\nUnique lesions: {ham['lesion_id'].nunique()} | images/lesion min={per_les.min()} "
          f"mean={per_les.mean():.2f} max={per_les.max()} | lesions with >1 image: {(per_les > 1).sum()}")
    print("Lesions with >1 different dx label:", int((ham.groupby("lesion_id")["dx"].nunique() > 1).sum()))
    print("Unique lesions per class:", ham.groupby("dx")["lesion_id"].nunique().to_dict())
    for c in ["dx_type", "sex", "localization", "dataset"]:
        if c in ham.columns: print(f"{c}:", ham[c].value_counts().head(10).to_dict())
    if "age" in ham.columns: print("age: missing", int(ham["age"].isna().sum()), "| describe", ham["age"].describe().round(1).to_dict())
    print("Duplicate image_id rows:", int(ham["image_id"].duplicated().sum()))
    ham_ids = set(ham["image_id"].astype(str))
    missing = [i for i in ham_ids if i not in stem2paths]
    print(f"Metadata rows with an image file: {len(ham_ids) - len(missing)}/{len(ham_ids)} | missing e.g. {missing[:5]}")
    SUMMARY["ham"] = {"rows": len(ham), "lesions": int(ham["lesion_id"].nunique()), "classes": vc.to_dict()}

# ---------- 5. ISIC 2019 ----------
hr("5. ISIC 2019 (external candidate)")
gt_p, gt = find_table({"image", "MEL", "NV"})
meta_p, meta = find_table({"image", "lesion_id"}, forbidden={"MEL"})
isic_ext = None
if gt is None: print("ISIC 2019 ground-truth CSV NOT found (need columns image, MEL, NV, ...).")
else:
    cls_cols = [c for c in ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"] if c in gt.columns]
    print("ground truth:", gt_p, "| rows:", len(gt), "| class columns:", cls_cols)
    print("rows with exactly one label:", int((gt[cls_cols].sum(1) == 1).sum()))
    gt["label"] = gt[cls_cols].idxmax(axis=1); gt["image"] = gt["image"].astype(str)
    print("Class distribution (all ISIC 2019):", gt["label"].value_counts().to_dict())
    if meta is not None:
        print("metadata:", meta_p, "| rows:", len(meta))
        gt = gt.merge(meta, on="image", how="left")
        pref = gt["lesion_id"].astype(str).str.extract(r"^([A-Za-z]+)")[0].fillna("NONE")
        print("lesion_id prefix counts (source hint):", pref.value_counts().to_dict())
        print("missing lesion_id:", int(gt["lesion_id"].isna().sum()))
    else: print("ISIC 2019 metadata CSV not found -> lesion_id unavailable for external set.")
    in_ham = gt["image"].isin(ham_ids) | gt["image"].str.replace("_downsampled", "", regex=False).isin(ham_ids)
    print(f"\nISIC 2019 images whose ID is in HAM10000: {int(in_ham.sum())}")
    isic_ext = gt[~in_ham].copy()
    print(f"Remaining non-HAM images (external candidate): {len(isic_ext)}")
    print("External class distribution:", isic_ext["label"].value_counts().to_dict())
    miss = [i for i in isic_ext["image"] if i not in stem2paths]
    print(f"External rows with an image file: {len(isic_ext) - len(miss)}/{len(isic_ext)} | missing e.g. {miss[:5]}")
    SUMMARY["isic_external"] = {"rows": int(len(isic_ext)), "classes": isic_ext["label"].value_counts().to_dict(),
                                "removed_as_ham": int(in_ham.sum())}

# ---------- 6. Label compatibility ----------
hr("6. LABEL COMPATIBILITY (HAM dx -> ISIC 2019 column)")
mapping = {"akiec": "AK", "bcc": "BCC", "bkl": "BKL", "df": "DF", "mel": "MEL", "nv": "NV", "vasc": "VASC"}
rows = []
for h, i in mapping.items():
    rows.append([h, i, int((ham["dx"] == h).sum()) if ham is not None else None,
                 int((isic_ext["label"] == i).sum()) if isic_ext is not None else None])
print(pd.DataFrame(rows, columns=["HAM dx", "ISIC col", "HAM n", "External n"]).to_string(index=False))
print("ISIC-only classes (to be excluded from external): SCC, UNK")

# ---------- 7. Image checks (sample) ----------
hr("7. IMAGE CHECKS (random sample of 200 per dataset)")
by_ds = collections.defaultdict(list)
for s, ps in stem2paths.items(): by_ds[ds_of(ps[0])].append(ps[0])
for ds, ps in by_ds.items():
    smp = random.sample(ps, min(200, len(ps)))
    sizes, modes, fmts, bad, mb = collections.Counter(), collections.Counter(), collections.Counter(), 0, []
    for p in smp:
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                sizes[im.size] += 1; modes[im.mode] += 1; fmts[im.format] += 1
            mb.append(os.path.getsize(p) / 1e6)
        except Exception: bad += 1
    print(f"\n[{ds}] images={len(ps)} | sizes(top5)={sizes.most_common(5)} | modes={dict(modes)} | "
          f"formats={dict(fmts)} | corrupt={bad}/{len(smp)} | mean file size={np.mean(mb) if mb else 0:.2f} MB")

# ---------- 8. Exact-duplicate & overlap check (file hashes) ----------
hr("8. DUPLICATE / OVERLAP CHECK (MD5 hashes)")
if ham is not None:
    ham_paths = [stem2paths[i][0] for i in ham_ids if i in stem2paths]
    ham_hash = collections.defaultdict(list)
    for p in ham_paths: ham_hash[md5(p)].append(os.path.splitext(os.path.basename(p))[0])
    dups = {h: v for h, v in ham_hash.items() if len(v) > 1}
    print(f"HAM10000: hashed {len(ham_paths)} images | groups of identical files with different image_id: {len(dups)}")
    if dups: print("  examples:", list(dups.values())[:3])
    if isic_ext is not None:
        ext_paths = [stem2paths[i][0] for i in isic_ext["image"] if i in stem2paths]
        smp = random.sample(ext_paths, min(1000, len(ext_paths)))
        hits = [os.path.basename(p) for p in smp if md5(p) in ham_hash]
        print(f"External sample of {len(smp)}: files byte-identical to a HAM image = {len(hits)} {hits[:5]}")
        SUMMARY["external_hash_overlap_in_sample"] = len(hits)
else: print("Skipped (HAM metadata not found).")

hr("9. SUMMARY (paste everything above back to Claude)")
print(json.dumps(SUMMARY, indent=2, default=str))
