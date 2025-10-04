import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

from datasets import ImageDataset
from transforms import train_transform, val_transform           
from model import ImageClassifier

if __name__ == "__main__":
    # -----------------------------
    # Load config
    # -----------------------------
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    device = config['training']['device'] if torch.cuda.is_available() else 'cpu'
    epochs = config['training']['epochs']
    batch_size = config['training']['batch_size']
    lr = config['training']['learning_rate']

    train_dir = config['data']['train_dir']
    val_dir = config['data']['val_dir']
    logs_dir = config['data']['logs_dir']
    checkpoints_dir = config['data']['checkpoints_dir']

    num_classes = config['model']['num_classes']
    model_name = config['model']['name']
    pretrained = config['model']['pretrained']

    # -----------------------------
    # Prepare datasets and loaders
    # -----------------------------
    train_dataset = ImageDataset(train_dir, transform=train_transform)
    val_dataset = ImageDataset(val_dir, transform=val_transform)

    print(f"Number of training samples: {len(train_dataset)}")
    print(f"Number of validation samples: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # -----------------------------
    # Model, criterion, optimizer
    # -----------------------------
    model = ImageClassifier(num_classes=num_classes, model_name=model_name, pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # -----------------------------
    # TensorBoard
    # -----------------------------
    os.makedirs(logs_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=logs_dir)

    # -----------------------------
    # Mixed precision scaler
    # -----------------------------
    scaler = torch.cuda.amp.GradScaler()  # okay even if CUDA not available

    # -----------------------------
    # Training loop
    # -----------------------------
    os.makedirs(checkpoints_dir, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        running_loss = 0

        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]")
        for imgs, labels in loop:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                outputs = model(imgs)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{epochs}], Average Loss: {avg_loss:.4f}")
        writer.add_scalar("Loss/train", avg_loss, epoch)

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                with torch.cuda.amp.autocast():
                    outputs = model(imgs)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        acc = correct / total
        print(f"Validation Accuracy: {acc:.4f}")
        writer.add_scalar("Accuracy/val", acc, epoch)

        # Save checkpoint
        torch.save(model.state_dict(), os.path.join(checkpoints_dir, f"model_epoch{epoch+1}.pth"))
