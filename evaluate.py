import torch
import torchvision
import torchvision.transforms as transforms
import sys
from models.cnn_model import CNNModel

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)


def get_test_loader(batch_size=64):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    test_dataset = torchvision.datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )

    return test_loader


def evaluate_model(lr):

    model = CNNModel().to(device)
    model_path = f"models/mnist_cnn_lr_{lr}.pth"

    model.load_state_dict(torch.load(model_path))
    model.eval()

    test_loader = get_test_loader()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Test Accuracy (lr={lr}): {accuracy:.2f}%")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Please provide learning rate used for training.")
        print("Example: python evaluate.py 0.001")
    else:
        lr_value = sys.argv[1]
        evaluate_model(lr_value)