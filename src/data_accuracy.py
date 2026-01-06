import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import accuracy_score


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# -----------------------------------------
# DATASET & LOADER
# -----------------------------------------
def load_datasets(base_dir="data"):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_set = datasets.ImageFolder(os.path.join(base_dir, "train"), transform=transform)
    val_set = datasets.ImageFolder(os.path.join(base_dir, "val"), transform=transform)
    test_set = datasets.ImageFolder(os.path.join(base_dir, "test"), transform=transform)

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

    return train_loader, val_loader, test_loader, len(train_set.classes)


# -----------------------------------------
# MODEL
# -----------------------------------------
def get_model(num_classes):
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)


# -----------------------------------------
# EVALUATION FUNCTION
# -----------------------------------------
def evaluate(model, dataloader):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    return acc


# -----------------------------------------
# TRAINING LOOP
# -----------------------------------------
def train_model(model, train_loader, val_loader, epochs=10):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(epochs):
        model.train()
        running_loss = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # Hitung accuracy tiap epoch
        train_acc = evaluate(model, train_loader)
        val_acc = evaluate(model, val_loader)

        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"Loss: {running_loss/len(train_loader):.4f}")
        print(f"Train Accuracy: {train_acc*100:.2f}%")
        print(f"Val Accuracy:   {val_acc*100:.2f}%")

    return model


# -----------------------------------------
# TESTING SET
# -----------------------------------------
def test_model(model, test_loader):
    test_acc = evaluate(model, test_loader)
    print("\n===========================")
    print(f"TEST ACCURACY: {test_acc*100:.2f}%")
    print("===========================")


# -----------------------------------------
# MAIN PROGRAM
# -----------------------------------------
if __name__ == "__main__":
    train_loader, val_loader, test_loader, num_classes = load_datasets()

    print(f"Detected {num_classes} Classes:", 
          train_loader.dataset.classes)

    model = get_model(num_classes)

    model = train_model(model, train_loader, val_loader, epochs=10)

    test_model(model, test_loader)

    # Simpan model
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/face_stress_model.pth")
    print("\nModel saved to: models/face_stress_model.pth")
