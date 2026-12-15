import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

# FER2013 standard 7 emotions
EMOTIONS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]


class EmotionCNN(nn.Module):

  def __init__(self, num_classes: int = 7):
    super().__init__()
    self.features = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),  # 48 -> 24
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),  # 24 -> 12
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),  # 12 -> 6
        nn.Dropout2d(0.2),
    )
    self.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128 * 6 * 6, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes),
    )

  def forward(self, x):
    x = self.features(x)
    return self.classifier(x)


def load_fer2013(csv_path: str):
  df = pd.read_csv(csv_path)
  pixels = np.array(
      [np.fromstring(p, sep=" ", dtype=np.float32) for p in df["pixels"]],
      dtype=np.float32,
  )
  X = pixels.reshape(-1, 1, 48, 48) / 255.0
  y = df["emotion"].to_numpy(dtype=np.int64)
  return X, y


def main():
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print("Using device:", device)

  X, y = load_fer2013("data/fer2013.csv")
  X_train, X_val, y_train, y_val = train_test_split(
      X, y, test_size=0.15, random_state=42, stratify=y
  )

  # Class weights for imbalanced emotions
  weights = compute_class_weight(
      class_weight="balanced", classes=np.unique(y_train), y=y_train
  )
  class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

  train_ds = TensorDataset(
      torch.tensor(X_train, dtype=torch.float32),
      torch.tensor(y_train, dtype=torch.long),
  )
  val_ds = TensorDataset(
      torch.tensor(X_val, dtype=torch.float32),
      torch.tensor(y_val, dtype=torch.long),
  )

  train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
  val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

  augment = transforms.RandomHorizontalFlip(p=0.5)

  model = EmotionCNN(num_classes=len(EMOTIONS)).to(device)
  criterion = nn.CrossEntropyLoss(weight=class_weights)
  optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

  os.makedirs("models", exist_ok=True)
  best_val_acc = 0.0
  epochs = 25

  for epoch in range(1, epochs + 1):
    model.train()
    train_loss, train_correct, total_train = 0.0, 0, 0

    for xb, yb in train_loader:
      xb, yb = xb.to(device), yb.to(device)
      xb = augment(xb)

      optimizer.zero_grad()
      logits = model(xb)
      loss = criterion(logits, yb)
      loss.backward()
      optimizer.step()

      train_loss += loss.item() * yb.size(0)
      train_correct += (logits.argmax(dim=1) == yb).sum().item()
      total_train += yb.size(0)

    model.eval()
    val_correct, total_val = 0, 0
    with torch.no_grad():
      for xb, yb in val_loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        val_correct += (logits.argmax(dim=1) == yb).sum().item()
        total_val += yb.size(0)

    train_acc = train_correct / total_train * 100
    val_acc = val_correct / total_val * 100
    print(
        f"Epoch {epoch:02d}/{epochs:02d} | "
        f"Loss: {train_loss / total_train:.4f} | "
        f"Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%"
    )

    if val_acc > best_val_acc:
      best_val_acc = val_acc
      torch.save(model.state_dict(), "models/emotion_cnn.pth")
      print(f"  -> Saved new best model (Val Acc: {best_val_acc:.2f}%)")


if __name__ == "__main__":
  main()