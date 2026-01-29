import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
import pandas as pd
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 Using device: {device}")

# ============================
# 🚀 CONFIGURATION
# ============================
data_dir = r"C:\archive"  # ✅ CHANGE THIS if your dataset is elsewhere
train_csv = os.path.join(data_dir, "train.csv")
valid_csv = os.path.join(data_dir, "valid.csv")
model_save_path = os.path.join(data_dir, "chexnet_trained.pth")
batch_size = 8
num_epochs = 5
learning_rate = 1e-4

# ============================
# ✅ VERIFY PATHS
# ============================
print("📂 Checking dataset paths...")
missing_files = []
if not os.path.exists(data_dir):
    raise FileNotFoundError(f"❌ Dataset directory not found: {data_dir}")
if not os.path.exists(train_csv):
    missing_files.append(train_csv)
if not os.path.exists(valid_csv):
    print(f"⚠️ Validation CSV not found, using train.csv instead of {valid_csv}")
    valid_csv = train_csv

if missing_files:
    print("❌ The following files are missing:")
    for f in missing_files:
        print("   -", f)
    raise FileNotFoundError("Please check your file paths before training.")

print("✅ All required files found.")
print(f"📄 Training CSV: {train_csv}")
print(f"📄 Validation CSV: {valid_csv}\n")

# ============================
# 🧩 DATA TRANSFORMS
# ============================
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
    'valid': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
}

# ============================
# 🧠 DATASET LOADING
# ============================
print("📂 Loading dataset from folders...")

train_folder = os.path.join(data_dir, "train")
valid_folder = os.path.join(data_dir, "valid")

if not os.path.exists(train_folder) or not os.path.exists(valid_folder):
    raise FileNotFoundError("❌ Dataset folders 'train' and 'valid' not found inside your dataset directory.")

train_dataset = datasets.ImageFolder(train_folder, transform=data_transforms['train'])
valid_dataset = datasets.ImageFolder(valid_folder, transform=data_transforms['valid'])
import random
indices = random.sample(range(len(train_dataset)),223414)
train_dataset.samples = [train_dataset.samples[i] for i in indices]
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

print(f"✅ Training samples: {len(train_dataset)}")
print(f"✅ Validation samples: {len(valid_dataset)}\n")

# ============================
# ⚙️ MODEL SETUP (DenseNet)
# ============================
print("🧠 Initializing DenseNet model...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 Using device: {device}\n")

model = models.densenet121(pretrained=True)
num_classes = len(train_dataset.classes)
model.classifier = nn.Linear(model.classifier.in_features, num_classes)

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# ============================
# 🎯 TRAINING LOOP
# ============================
print("🚀 Starting training...\n")
for epoch in range(num_epochs):
    print(f"Epoch {epoch+1}/{num_epochs}")
    model.train()
    running_loss = 0.0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)
    print(f"🟢 Training loss: {epoch_loss:.4f}")

print("\n✅ Training complete. Saving model...")
torch.save(model.state_dict(), model_save_path)
print(f"💾 Model saved to: {model_save_path}")
