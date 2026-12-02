import torch
from torch.utils.data import Dataset
from PIL import Image

class BanglaFNDDataset(Dataset):
    def __init__(self, df, tokenizer, transform, modality="text+image"):
        self.df = df.reset_index(drop=True)
        self.tok = tokenizer
        self.tf = transform
        self.modality = modality

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        out = {"label": torch.tensor(r.label, dtype=torch.long)}
        if self.modality in ("text", "text+image"):
            enc = self.tok(str(r.text), truncation=True, max_length=512,
                           padding="max_length", return_tensors="pt")
            out["input_ids"] = enc["input_ids"].squeeze(0)
            out["attention_mask"] = enc["attention_mask"].squeeze(0)
        if self.modality in ("image", "text+image"):
            img = Image.open(r.image_path).convert("RGB")
            out["pixel_values"] = self.tf(img)
        return out
