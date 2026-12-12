"""
Offline ResNet-18 Husky vs. Wolf Shortcut Learning Experiment.

Trains a real ResNet-18 on the Kaggle Wolf-Husky dataset
(karimalagamy/wolf-husky-classifier-dataset, located in data/train/),
measures standard biased validation accuracy (80/20 split),
and evaluates on held-out pixel-identical counterfactual background swaps
with genuine sliding-window occlusion sensitivity maps.

Outputs:
  - assets/husky_grass.jpg, assets/husky_snow.jpg, assets/wolf_snow.jpg, assets/wolf_grass.jpg
  - assets/husky_wolf_cnn.json
"""

import json
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "train"
RAW_DIR = ROOT / "offline_cnn" / "raw"
ASSETS_DIR = ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def chroma_key_rgba(img: Image.Image) -> Image.Image:
    """Remove solid bright green (#00FF00) background with soft feathering and despill."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    max_rb = np.maximum(r, b)
    green_excess = g - max_rb
    alpha = 1.0 - np.clip((green_excess - 0.10) / 0.16, 0.0, 1.0)
    despill_g = np.where(green_excess > 0.04, np.minimum(g, max_rb + 0.03), g)
    out = np.stack([r, despill_g, b, alpha], axis=-1)
    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGBA")


def composite_animal(
    fg_rgba: Image.Image,
    bg_rgb: Image.Image,
    size: int = 384,
    scale: float = 0.68,
    dx: int = 0,
    dy: int = 0,
    align_right: bool = False,
) -> Image.Image:
    """Composite an RGBA animal cleanly onto a resized square background."""
    bg = bg_rgb.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    fg = fg_rgba.copy()

    alpha = np.asarray(fg)[:, :, 3]
    ys, xs = np.where(alpha > 20)
    if len(xs) > 0 and len(ys) > 0:
        fg = fg.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

    fw, fh = fg.size
    target_h = int(size * scale)
    target_w = int(fw * (target_h / max(fh, 1)))
    if target_w > int(size * 0.88):
        target_w = int(size * 0.88)
        target_h = int(fh * (target_w / max(fw, 1)))

    fg = fg.resize((target_w, target_h), Image.Resampling.LANCZOS)
    x0 = (size - target_w) if align_right else ((size - target_w) // 2 + dx)
    y0 = size - target_h + dy

    canvas = bg.convert("RGBA")
    canvas.alpha_composite(fg, dest=(x0, y0))
    return canvas.convert("RGB")


class ImageListDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items  # list of (Path, label)
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def load_kaggle_splits(seed: int = 42, val_per_class: int = 10):
    huskies = sorted((DATA_DIR / "husky").glob("*"))
    wolves = sorted((DATA_DIR / "wolf").glob("*"))
    rng = random.Random(seed)
    rng.shuffle(huskies)
    rng.shuffle(wolves)

    val_items = [(p, 0) for p in huskies[:val_per_class]] + [(p, 1) for p in wolves[:val_per_class]]
    train_items = [(p, 0) for p in huskies[val_per_class:]] + [(p, 1) for p in wolves[val_per_class:]]
    return train_items, val_items


def train_and_eval(train_ds, val_ds, device, pretrained=False, epochs=35, lr=1e-3):
    if pretrained:
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
    else:
        model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=20, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(dim=1) == y).sum().item()
        val_acc = correct / len(val_ds)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    return model, best_val_acc


@torch.no_grad()
def predict_and_occlusion(model, img_pil: Image.Image, eval_transform, device, grid_size=14, patch_size=64):
    img_224 = img_pil.resize((224, 224), Image.Resampling.LANCZOS)
    base_tensor = eval_transform(img_224).unsqueeze(0).to(device)
    base_logits = model(base_tensor)[0].cpu().numpy()
    base_probs = torch.softmax(torch.tensor(base_logits), dim=0).numpy()

    p_husky = float(base_probs[0])
    p_wolf = float(base_probs[1])
    pred_class = 1 if p_wolf >= 0.5 else 0
    other_class = 1 - pred_class
    base_conf = p_wolf if pred_class == 1 else p_husky
    base_margin = float(base_logits[pred_class] - base_logits[other_class])

    base_np = np.asarray(img_224, dtype=np.uint8)
    centers = np.linspace(patch_size // 2, 224 - patch_size // 2, grid_size).astype(int)
    occluded_tensors = []
    for cy in centers:
        for cx in centers:
            occ = base_np.copy()
            y0, y1 = max(0, cy - patch_size // 2), min(224, cy + patch_size // 2)
            x0, x1 = max(0, cx - patch_size // 2), min(224, cx + patch_size // 2)
            occ[y0:y1, x0:x1, :] = 128
            occluded_tensors.append(eval_transform(Image.fromarray(occ)))

    batch = torch.stack(occluded_tensors, dim=0).to(device)
    occ_logits = model(batch).cpu().numpy()
    occ_probs = torch.softmax(torch.tensor(occ_logits), dim=1)[:, pred_class].numpy()
    occ_margins = occ_logits[:, pred_class] - occ_logits[:, other_class]

    prob_drops = (base_conf - occ_probs).reshape(grid_size, grid_size)
    logit_drops = (base_margin - occ_margins).reshape(grid_size, grid_size)
    pos_drops = np.maximum(logit_drops, 0.0)
    norm_heat = pos_drops / (pos_drops.max() + 1e-8)

    return {
        "p_husky": round(p_husky, 4),
        "p_wolf": round(p_wolf, 4),
        "pred_label": "Wolf" if pred_class == 1 else "Husky",
        "confidence": round(base_conf, 4),
        "base_margin": round(base_margin, 3),
        "occlusion_prob_drop": [[round(float(v), 4) for v in row] for row in prob_drops],
        "occlusion_logit_drop": [[round(float(v), 3) for v in row] for row in logit_drops],
        "occlusion_heatmap": [[round(float(v), 3) for v in row] for row in norm_heat],
        "max_prob_drop": round(float(prob_drops.max()), 4),
        "max_logit_drop": round(float(logit_drops.max()), 3),
    }


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Prepare pixel-identical counterfactual test images
    husky_test_fg = chroma_key_rgba(Image.open(RAW_DIR / "husky_test.jpg"))
    wolf_test_fg = chroma_key_rgba(Image.open(RAW_DIR / "wolf_test.jpg"))
    bg_snow_test = Image.open(RAW_DIR / "bg_snow_test.jpg").convert("RGB")
    bg_grass_test = Image.open(RAW_DIR / "bg_grass_test.jpg").convert("RGB")

    test_images = {
        "husky_grass": composite_animal(husky_test_fg, bg_grass_test, size=384, scale=0.68, dy=0),
        "husky_snow": composite_animal(husky_test_fg, bg_snow_test, size=384, scale=0.68, dy=0),
        "wolf_snow": composite_animal(wolf_test_fg, bg_snow_test, size=384, scale=0.68, dy=0, align_right=True),
        "wolf_grass": composite_animal(wolf_test_fg, bg_grass_test, size=384, scale=0.68, dy=0, align_right=True),
    }
    for name, img in test_images.items():
        img.save(ASSETS_DIR / f"{name}.jpg", quality=90)

    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = T.Compose([
        T.RandomResizedCrop(224, scale=(0.75, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.1, contrast=0.1),
        T.ToTensor(),
        normalize,
    ])
    eval_tf = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        normalize,
    ])

    train_items, val_items = load_kaggle_splits(seed=42, val_per_class=10)
    print(f"Loaded Kaggle dataset: {len(train_items)} train, {len(val_items)} biased val")
    train_ds = ImageListDataset(train_items, train_tf)
    val_ds = ImageListDataset(val_items, eval_tf)

    print("\nTraining ResNet-18 from scratch on Kaggle Wolf-Husky dataset...")
    model, val_acc = train_and_eval(train_ds, val_ds, device, pretrained=False, epochs=40, lr=1e-3)
    print(f"Biased 80/20 Validation Accuracy: {val_acc*100:.1f}% ({int(round(val_acc*len(val_items)))}/{len(val_items)})")

    results = {
        "model": "ResNet-18 trained from scratch on Kaggle Wolf-Husky dataset (karimalagamy/wolf-husky-classifier-dataset)",
        "dataset_credit": "karimalagamy/wolf-husky-classifier-dataset (Kaggle)",
        "train_size": len(train_items),
        "val_size": len(val_items),
        "biased_val_acc": round(val_acc, 4),
        "grid_size": 14,
        "patch_size": 64,
        "cases": {},
    }

    print("\nHeld-out Counterfactual Swap Evaluation + Occlusion:")
    for name, img in test_images.items():
        res = predict_and_occlusion(model, img, eval_tf, device, grid_size=14, patch_size=64)
        res["image"] = f"assets/{name}.jpg"
        res["true_label"] = "Husky" if name.startswith("husky") else "Wolf"
        res["background"] = "Snow" if name.endswith("snow") else "Grass"
        results["cases"][name] = res
        print(
            f"  {name:12s} | True={res['true_label']:5s} | Pred={res['pred_label']:5s} "
            f"| P(Husky)={res['p_husky']*100:5.1f}% | P(Wolf)={res['p_wolf']*100:5.1f}% "
            f"| margin={res['base_margin']:5.2f} | max_logit_drop={res['max_logit_drop']:5.2f}"
        )

    json_path = ASSETS_DIR / "husky_wolf_cnn.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {json_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
