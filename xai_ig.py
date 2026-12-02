import sys, os, numpy as np, pandas as pd, torch
from PIL import Image
from transformers import AutoTokenizer
from torchvision import transforms
from captum.attr import LayerIntegratedGradients
sys.path.append("/content/drive/MyDrive/bangla_fnd/src")
from models import build

ROOT = "/content/drive/MyDrive/bangla_fnd"
os.makedirs(f"{ROOT}/xai", exist_ok=True)

df = pd.read_csv(f"{ROOT}/data/manifest.csv")
df = df[(df.subset == "SemanticSwap") & (df.split == "test")].head(10)
print(f"Explaining {len(df)} samples")

tok = AutoTokenizer.from_pretrained("csebuetnlp/banglabert_small")
model, _ = build("proposed")

# CPU mapping fix
checkpoint = torch.load(f"{ROOT}/checkpoints/proposed_SemanticSwap.pt", map_location='cpu')
model.load_state_dict(checkpoint)
model.eval().cuda() if torch.cuda.is_available() else model.eval()

tf = transforms.Compose([
    transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def forward_text(input_ids, attention_mask):
    bsz = input_ids.shape[0]
    img = tf(Image.new("RGB", (224,224))).unsqueeze(0)
    img = img.expand(bsz, -1, -1, -1)
    if torch.cuda.is_available(): img = img.cuda()
    return model({"input_ids": input_ids,
                  "attention_mask": attention_mask,
                  "pixel_values": img}, use_gate=False)

lig = LayerIntegratedGradients(forward_text, model.base.text.embeddings)

with open(f"{ROOT}/xai/ig_output.txt", "w") as f:
    for i in range(len(df)):
        row = df.iloc[i]
        enc = tok(row.text, truncation=True, max_length=128, padding="max_length", return_tensors="pt")
        ids = enc["input_ids"].cuda() if torch.cuda.is_available() else enc["input_ids"]
        mask = enc["attention_mask"].cuda() if torch.cuda.is_available() else enc["attention_mask"]
        baseline = torch.zeros_like(ids)
        
        # FIX: Added target=1 to tell Captum to explain the Fake class prediction
        attrs = lig.attribute(ids, baselines=baseline, target=1, additional_forward_args=(mask,))
        scores = attrs.sum(-1).squeeze(0).cpu().detach().numpy()
        tokens = tok.convert_ids_to_tokens(ids[0].cpu().numpy())
        top = sorted(zip(tokens, scores), key=lambda x: abs(x[1]), reverse=True)[:10]
        
        f.write(f"--- Sample {i} (label={row.label}) ---\n")
        for t, s in top:
            f.write(f"  {t}: {s:+.4f}\n")
        f.write("\n")
        print(f"Done sample {i}")
print("Saved ig_output.txt")
