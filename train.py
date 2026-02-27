import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import argparse
from models.cnn_model import CNNModel

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)


def get_data_loaders(batch_size=64):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = torchvision.datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = torchvision.datasets.MNIST(
        root="./data",
        train=False,
        transform=transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )

    return train_loader, test_loader


def train_model(epochs=8, lr=0.001, batch_size=64):

    train_loader, test_loader = get_data_loaders(batch_size)

    model = CNNModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    loss_history = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)
        loss_history.append(epoch_loss)

        print(f"Epoch [{epoch+1}/{epochs}] Loss: {epoch_loss:.4f}")

    # Save model with LR in filename
    model_path = f"models/mnist_cnn_lr_{lr}.pth"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved at {model_path}")

    # Save loss curve
    plt.plot(loss_history)
    plt.title(f"Training Loss (lr={lr})")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig(f"loss_curve_lr_{lr}.png")
    plt.close()

    print("Loss curve saved.")

    return model, test_loader


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CNN on MNIST")

    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=64)

    args = parser.parse_args()

    train_model(
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size
    )