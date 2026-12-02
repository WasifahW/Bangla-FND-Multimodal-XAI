import os, glob
import pandas as pd
from sklearn.model_selection import train_test_split

RAW = "/content/drive/MyDrive/bangla_fnd/data/raw"
OUT = "/content/drive/MyDrive/bangla_fnd/data/manifest.csv"

SUBSETS = ["master_enriched", "RandomSwap", "SemanticSwap", 
           "AdversarialEdit", "LinguisticAttack", "AdversarialGen"]

TEXT_COL  = "content"
IMAGE_COL = "image_path"
LABEL_COL = "label_id"

rows = []

for subset in SUBSETS:
    outer_folder = os.path.join(RAW, subset)
    if not os.path.isdir(outer_folder):
        print(f"WARNING: missing folder {outer_folder}")
        continue

    inner_folders = [f for f in glob.glob(os.path.join(outer_folder, "*")) if os.path.isdir(f)]
    folder = inner_folders[0] if inner_folders else outer_folder

    csvs = glob.glob(os.path.join(folder, "*.csv"))
    if not csvs:
        print(f"WARNING: no CSV found in {folder}")
        continue
    
    csv_path = [c for c in csvs if "train.csv" in c][0] if any("train.csv" in c for c in csvs) else csvs[0]
    
    print(f"{subset}: loading {os.path.basename(csv_path)}...")
    df = pd.read_csv(csv_path)

    for i, r in df.iterrows():
        img_name = str(r[IMAGE_COL])
        candidates = [
            os.path.join(folder, "images", img_name),
            os.path.join(folder, img_name),
            os.path.join(outer_folder, "images", img_name),
            os.path.join(outer_folder, img_name),
        ]
        img_path = next((c for c in candidates if os.path.exists(c)), None)
        if img_path is None:
            continue
            
        split_name = "train"
        if "test.csv" in csv_path: split_name = "test"
        elif "val.csv" in csv_path: split_name = "val"

        rows.append({
            "id": f"{subset}_{i:05d}",
            "subset": subset,
            "text": str(r[TEXT_COL]),
            "image_path": img_path,
            "label": int(r[LABEL_COL]),
            "split": split_name,
            "source_article_id": str(r.get("article_id", f"{subset}_{i:05d}")),
        })

out = pd.DataFrame(rows)

if "val" not in out["split"].unique() and len(out) > 0:
    print("\nSplitting master dataset into train/val/test...")
    unique_sources = out.drop_duplicates("source_article_id")[["source_article_id", "label"]]
    train_src, temp_src = train_test_split(unique_sources, test_size=0.2, stratify=unique_sources.label, random_state=42)
    val_src, test_src = train_test_split(temp_src, test_size=0.5, stratify=temp_src.label, random_state=42)

    train_ids = set(train_src.source_article_id)
    val_ids   = set(val_src.source_article_id)

    def assign(sid):
        if sid in train_ids: return "train"
        if sid in val_ids:   return "val"
        return "test"

    out["split"] = out["source_article_id"].apply(assign)

print(f"\nTotal usable rows: {len(out)}")
out.to_csv(OUT, index=False)
print("\nSplit counts:")
print(out.groupby(["subset", "split"]).size())
