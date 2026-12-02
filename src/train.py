import argparse, time, random, os, sys
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer
from torchvision import transforms
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, matthews_corrcoef,
                             confusion_matrix)
sys.path.append("/content/drive/MyDrive/bangla_fnd/src")
from dataset import BanglaFNDDataset
from models import build

ROOT = "/content/drive/MyDrive/bangla_fnd"

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--subset", required=True)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--no_gate", action="store_true")
a = p.parse_args()

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
torch.cuda.manual_seed_all(a.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

df = pd.read_csv(f"{ROOT}/data/manifest.csv")
df = df[df.subset == a.subset]
print(f"{a.subset}: {len(df)} rows")

tok_name = "FacebookAI/xlm-roberta-base" if a.model == "xlmr" else "csebuetnlp/banglabert_small"
tok = AutoTokenizer.from_pretrained(tok_name)

train_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
test_tf = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

model, modality = build(a.model)
model = model.to(device)

dl = {}
for sp, tf in [("train", train_tf), ("val", test_tf), ("test", test_tf)]:
    sub = df[df.split == sp]
    print(f"  {sp}: {len(sub)} samples")
    ds = BanglaFNDDataset(sub, tok, tf, modality)
    dl[sp] = DataLoader(ds, batch_size=a.batch_size,
                        shuffle=(sp=="train"), num_workers=2)

opt = AdamW(model.parameters(), lr=2e-5)

def run_eval(split):
    model.eval()
    preds, labels, probs = [], [], []
    with torch.no_grad():
        for b in dl[split]:
            y = b.pop("label").to(device)
            for k in b: b[k] = b[k].to(device)
            with torch.cuda.amp.autocast():
                if a.model == "proposed":
                    logits = model(b, use_gate=not a.no_gate)
                else:
                    logits = model(b)
            probs.append(torch.softmax(logits, -1)[:,1].cpu().numpy())
            preds.append(logits.argmax(-1).cpu().numpy())
            labels.append(y.cpu().numpy())
    return (np.concatenate(preds),
            np.concatenate(labels),
            np.concatenate(probs))

best_f1, best_state, patience = -1, None, 0
t0 = time.time()

checkpoint_path = f"{ROOT}/checkpoints/{a.model}_{a.subset}.pt"

for ep in range(a.epochs):
    model.train()
    for b in dl["train"]:
        y = b.pop("label").to(device)
        for k in b:
            b[k] = b[k].to(device)

        opt.zero_grad()

        with torch.cuda.amp.autocast():
            if a.model == "proposed":
                logits = model(b, use_gate=not a.no_gate)
            else:
                logits = model(b)
            loss = torch.nn.functional.cross_entropy(logits, y)

        loss.backward()
        opt.step()

    p_, l_, _ = run_eval("val")
    f = f1_score(l_, p_, average="macro")
    print(f"epoch {ep+1} val_macro_f1={f:.4f}")

    if f > best_f1:
        best_f1 = f
        patience = 0
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        torch.save(best_state, checkpoint_path)
        print(f"Checkpoint saved after epoch {ep+1}")
    else:
        patience += 1
        if patience >= 2:
            break

if best_state is None:
    raise RuntimeError("Training failed: no valid checkpoint was created.")

model.load_state_dict(best_state)
model.to(device)
train_time = time.time() - t0
train_time = time.time() - t0

model.eval(); n = 0; t1 = time.time()
with torch.no_grad():
    for b in dl["test"]:
        b.pop("label")
        for k in b: b[k] = b[k].to(device)
        if a.model == "proposed":
            _ = model(b, use_gate=not a.no_gate)
        else:
            _ = model(b)
        n += b["pixel_values"].size(0) if "pixel_values" in b else b["input_ids"].size(0)
infer_ms = (time.time() - t1) * 1000 / n

preds, labels, probs = run_eval("test")
cm = confusion_matrix(labels, preds).ravel()
tn, fp, fn, tp = cm if len(cm) == 4 else (0,0,0,0)
row = dict(
    model=a.model + ("_nogate" if a.no_gate else ""),
    subset=a.subset, seed=a.seed,
    accuracy=accuracy_score(labels, preds),
    precision=precision_score(labels, preds, zero_division=0),
    recall=recall_score(labels, preds, zero_division=0),
    f1=f1_score(labels, preds),
    macro_f1=f1_score(labels, preds, average="macro"),
    weighted_f1=f1_score(labels, preds, average="weighted"),
    roc_auc=roc_auc_score(labels, probs),
    mcc=matthews_corrcoef(labels, preds),
    fpr=fp/(fp+tn) if (fp+tn)>0 else 0,
    fnr=fn/(fn+tp) if (fn+tp)>0 else 0,
    train_time_sec=train_time,
    inference_time_ms=infer_ms,
    n_train=len(dl["train"].dataset),
    n_test=len(dl["test"].dataset),
)
out = f"{ROOT}/results/metrics.csv"
pd.DataFrame([row]).to_csv(out, mode="a",
    header=not os.path.exists(out), index=False)
print("Saved:", row)
