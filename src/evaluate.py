import os
import torch
from torchvision import transforms
from PIL import Image
from model import ImageClassifier

# === Auto-select latest checkpoint ===
checkpoint_dir = "checkpoints"
checkpoints = sorted(
    [f for f in os.listdir(checkpoint_dir) if f.endswith(".pth")],
    key=lambda x: int(x.split("epoch")[-1].split(".pth")[0])
)

if not checkpoints:
    raise FileNotFoundError("No checkpoint found in 'checkpoints/' folder.")
latest_checkpoint = os.path.join(checkpoint_dir, checkpoints[-1])
print(f"✅ Using latest checkpoint: {latest_checkpoint}")

# === Load model ===
num_classes = 4
model = ImageClassifier(num_classes=num_classes)
model.load_state_dict(torch.load(latest_checkpoint, map_location="cpu"))
model.eval()

# === Define transforms (same as validation) ===
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# === Path to test image ===
# Example: change below to any image path you want to test
image_path = "data/raw/cats/5_img.jpg"

if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image not found: {image_path}")

# === Load and transform image ===
img = Image.open(image_path).convert("RGB")
img = transform(img).unsqueeze(0)  # add batch dimension

# === Predict ===
with torch.no_grad():
    outputs = model(img)
    _, predicted = torch.max(outputs, 1)

classes = ["bike", "car", "cat", "dog"]  # adjust if your dataset changes
print(f"\n🎯 Predicted class: {classes[predicted.item()]}")
