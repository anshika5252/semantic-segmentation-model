import os
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

# ==============================
# STEP 1: Build Global Class Map
# ==============================

def build_class_map(mask_root):
    all_values = set()
    for root, _, files in os.walk(mask_root):
        for file in files:
            path = os.path.join(root, file)
            mask = np.array(Image.open(path))
            unique_vals = np.unique(mask)
            all_values.update(unique_vals)

    sorted_vals = sorted(list(all_values))
    class_map = {val: idx for idx, val in enumerate(sorted_vals)}

    print("Detected Classes:", sorted_vals)
    print("Total Classes:", len(sorted_vals))

    return class_map, len(sorted_vals)

CLASS_MAP, NUM_CLASSES = build_class_map("dataset/data/train/masks")


# ==============================
# STEP 2: Dataset
# ==============================

class SegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        
        # LIMIT DATA FOR SPEED (HACKATHON MODE)
        self.images = os.listdir(image_dir)[:1000]

        self.img_transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        image = self.img_transform(image)

        # Resize mask SAME as image
        mask = mask.resize((128, 128), Image.NEAREST)
        mask = np.array(mask)

        # Remap mask values
        remapped_mask = np.zeros_like(mask)
        for original_val, new_val in CLASS_MAP.items():
            remapped_mask[mask == original_val] = new_val

        mask = torch.from_numpy(remapped_mask).long()

        return image, mask


# ==============================
# STEP 3: Model
# ==============================

model = torchvision.models.segmentation.deeplabv3_mobilenet_v3_large(weights="DEFAULT")
model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)

device = torch.device("cpu")
model.to(device)

# ==============================
# STEP 4: DataLoader
# ==============================

train_dataset = SegmentationDataset(
    "dataset/data/train/images",
    "dataset/data/train/masks"
)

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)

# ==============================
# STEP 5: Training
# ==============================

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

EPOCHS = 1

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, masks in train_loader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)["out"]

        loss = criterion(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader)}")

torch.save(model.state_dict(), "model.pth")
print("Training complete. Model saved.")
