import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import numpy as np
import random

from model_cnn import DigitCNN


def preprocess_data():

    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False
    )

    return train_loader, test_loader


def train_model(train_loader):

    model = DigitCNN()

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    epochs = 5

    for epoch in range(epochs):

        model.train()

        running_loss = 0

        for images, labels in train_loader:

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)

        print(
            f"Epoch {epoch+1}/{epochs}, "
            f"Loss: {avg_loss:.4f}"
        )

    return model


def evaluate_model(model, test_loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            total += labels.size(0)

            correct += (
                predictions == labels
            ).sum().item()

    accuracy = 100 * correct / total

    print(
        f"Test Accuracy: {accuracy:.2f}%"
    )


def save_model(
    model,
    model_path="digit_cnn.pth"
):

    torch.save(
        model.state_dict(),
        model_path
    )

    print(
        f"Model saved to {model_path}"
    )


def main():

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    train_loader, test_loader = preprocess_data()

    model = train_model(train_loader)

    evaluate_model(
        model,
        test_loader
    )

    save_model(model)


if __name__ == "__main__":
    main()