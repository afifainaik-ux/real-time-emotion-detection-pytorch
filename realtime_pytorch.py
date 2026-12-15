import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EMOTIONS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]
MODEL_PATH = "models/emotion_cnn.pth"


class EmotionCNN(nn.Module):
  def __init__(self, num_classes: int = 7):
    super().__init__()
    self.features = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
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


def main():
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  model = EmotionCNN(num_classes=len(EMOTIONS)).to(device)
  model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
  model.eval()

  face_cascade = cv2.CascadeClassifier(
      cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
  )

  cap = cv2.VideoCapture(0)
  if not cap.isOpened():
    raise RuntimeError("Webcam open nahi ho paya. Camera index (0/1) check karo.")

  while True:
    ret, frame = cap.read()
    if not ret:
      break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5, minSize=(48, 48)
    )

    for x, y, w, h in faces:
      roi = gray[y : y + h, x : x + w]
      resized = cv2.resize(roi, (48, 48), interpolation=cv2.INTER_AREA)
      tensor = (
          torch.from_numpy(resized.astype(np.float32) / 255.0)
          .unsqueeze(0)
          .unsqueeze(0)
          .to(device)
      )

      with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)

      label_text = f"{EMOTIONS[idx.item()]}: {conf.item() * 100:.1f}%"
      cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
      cv2.putText(
          frame,
          label_text,
          (x, max(y - 10, 20)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.75,
          (0, 255, 0),
          2,
      )

    cv2.imshow("Real-Time Emotion Detection (PyTorch)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
      break

  cap.release()
  cv2.destroyAllWindows()


if __name__ == "__main__":
  main()