import sys, os, numpy as np, pandas as pd, torch
import torch.nn as nn
from PIL import Image
from transformers import AutoTokenizer
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
sys.path.append("/content/drive/MyDrive/bangla_fnd/src")
from models import build

ROOT = "/content/drive/MyDrive/bangla_fnd"
os.makedirs(f"{ROOT}/xai", exist_ok=True)

df = pd.read_csv(f"{ROOT}/data/manifest.csv")
df = df[(df.subset == "SemanticSwap") & (df.split == "test")].head(10)
print(f"Explaining {len(df)} images")

tok = AutoTokenizer.from_pretrained("csebuetnlp/banglabert_small")
model, _ = build("proposed")
model.load_state_dict(torch.load(f"{ROOT}/checkpoints/proposed_SemanticSwap.pt"))
model.eval().cuda() if torch.cuda.is_available() else model.eval()

target_layer = model.base.img.blocks[-1].norm1

tf = transforms.Compose([
    transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# 1. Wrapper so Grad-CAM only sees the image tensor
class GradCAMWrapper(nn.Module):
    def __init__(self, model, input_ids, attention_mask):
        super().__init__()
        self.model = model
        self.input_ids = input_ids
        self.attention_mask = attention_mask
    def forward(self, pixel_values):
        return self.model({
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "pixel_values": pixel_values
        })

# 2. Function to reshape ViT patches (197, 768) into a 2D grid (14x14)
def reshape_transform(tensor, height=14, width=14):
    # Remove the CLS token (first patch) and reshape to (Batch, H, W, Channels)
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    # Transpose to (Batch, Channels, H, W) which is what Grad-CAM expects
    result = result.transpose(2, 3).transpose(1, 2)
    return result

for i in range(len(df)):
    row = df.iloc[i]
    img = Image.open(row.image_path).convert("RGB")
    img_t = tf(img).unsqueeze(0)
    enc = tok(row.text, truncation=True, max_length=512, padding="max_length", return_tensors="pt")
    
    if torch.cuda.is_available():
        img_t = img_t.cuda()
        enc = {k: v.cuda() for k, v in enc.items()}
        
    wrapped_model = GradCAMWrapper(model, enc["input_ids"], enc["attention_mask"])
    
    # 3. Pass the reshape transform to Grad-CAM
    cam = GradCAM(model=wrapped_model, target_layers=[target_layer], reshape_transform=reshape_transform)
    
    grayscale = cam(input_tensor=img_t, targets=None)[0]
    
    rgb = np.array(img.resize((224,224))) / 255.0
    vis = show_cam_on_image(rgb, grayscale, use_rgb=True)
    Image.fromarray(vis).save(f"{ROOT}/xai/gradcam_{i}.png")
    print(f"saved gradcam_{i}.png")
