# ============================================================================
# RoFD research code
# Source: uploaded notebook cell 8
# Purpose: Recover and inspect previous Kaggle outputs/checkpoints
# NOTE: This file preserves the original experiment code; see repository
# README.md for the intended Kaggle execution order and runtime requirements.
# ============================================================================
# ===== Check for previous RoFD outputs (run in ONE Kaggle cell, no GPU needed) =====
import os, json, glob, shutil

roots = ["/kaggle/working", "/kaggle/input"]
print("1) results_summary.json files found:")
found = []
for r in roots:
    for dp, dn, fn in os.walk(r):
        if "results_summary.json" in fn:
            found.append(os.path.join(dp, "results_summary.json"))
if not found:
    print("   NONE")
for p in found:
    try:
        d = json.load(open(p))
    except Exception as e:
        print("   ", p, "-> unreadable:", e); continue
    print(f"\n   {p}\n   run={d.get('run')} | split_hash={d.get('split_hash')}")
    for tag, rec in d.get("runs", {}).items():
        if "results" in rec:
            t, e = rec["results"]["test"]["metrics"], rec["results"]["external"]["metrics"]
            src = " (from earlier log)" if "source" in rec else ""
            print(f"   DONE  {tag:<18} test bal-acc {t.get('balanced_accuracy', float('nan')):.4f} | "
                  f"external bal-acc {e.get('balanced_accuracy', float('nan')):.4f}{src}")
        else:
            print(f"   FAIL  {tag:<18} {rec.get('error', '')[:80]}")

print("\n2) prediction files (needed for ensemble / significance tests):")
for r in roots:
    preds = sorted(glob.glob(f"{r}/**/predictions/*_test.csv", recursive=True))
    for p in preds:
        print("   ", p)
    if not preds:
        print(f"    none under {r}")

print("\n3) checkpoints (an unfinished run can be resumed from *_last.pt):")
for r in roots:
    for p in sorted(glob.glob(f"{r}/**/*.pt", recursive=True)):
        print(f"    {p}  ({os.path.getsize(p) / 1e6:.0f} MB)")

print("\n4) zip files:")
for r in roots:
    for p in sorted(glob.glob(f"{r}/**/*.zip", recursive=True)):
        print("   ", p)

if os.path.isdir("/kaggle/working/outputs"):
    z = shutil.make_archive("/kaggle/working/outputs_RoFD-final_recovered", "zip", "/kaggle/working/outputs")
    print("\nOutputs found in /kaggle/working -> zipped:", z, "(download it from the Output panel)")
