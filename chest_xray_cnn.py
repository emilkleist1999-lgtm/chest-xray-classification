# -*- coding: utf-8 -*-
"""
Chest X-ray pneumonia classification with a small CNN.

This script combines model training, final evaluation, and visualisation.
Expected dataset structure:

data/split_data/
    training/
        normal/
        pneumonia/
    validation/
        normal/
        pneumonia/
    testing/
        normal/
        pneumonia/

The dataset itself is not included in this project.
"""

import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    ConfusionMatrixDisplay,
)
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.transforms import Grayscale, Compose, Resize, RandomRotation, ToTensor


# ============================================================
# SETTINGS
# ============================================================

SEED = 42
INPUT_DIM = (64, 64)
CHANNEL_DIM = 1
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.0005
PATIENCE = 10

# Set XRAY_DATA to the location of the split dataset if it is not
# stored in the default project folder.
DATA_PATH = Path(
    os.environ.get("XRAY_DATA", "data/split_data")
).expanduser()

RESULTS_PATH = Path("results")
FIGURES_PATH = RESULTS_PATH / "figures"
MODEL_PATH = RESULTS_PATH / "best_model.pth"

# The file is not a chest X-ray and must not be used.
EXCLUDED_FILENAME = "385_normal.jpg"


# ============================================================
# REPRODUCIBILITY AND DEVICE
# ============================================================

def set_seed(seed=SEED):
    """Set random seeds to make the experiment more reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Improve reproducibility for cuDNN operations.
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_seed()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("DEVICE INFORMATION")
print("=" * 60)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Using CPU")

print("=" * 60)


# ============================================================
# CREATE OUTPUT DIRECTORIES AND CHECK DATA
# ============================================================

FIGURES_PATH.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset folder was not found: {DATA_PATH.resolve()}\n"
        "Set the XRAY_DATA environment variable or place the data "
        "in data/split_data."
    )


# ============================================================
# DATA TRANSFORMATIONS
# ============================================================

# Random augmentation is only applied to training images.
# Horizontal flipping is not used. Small rotations are used to
# account for minor differences in patient positioning.

train_transform = Compose(
    [
        Grayscale(num_output_channels=CHANNEL_DIM),
        Resize(INPUT_DIM),
        RandomRotation(10),
        ToTensor(),
    ]
)

# Validation and test images are only resized and converted to
# grayscale. They are not randomly augmented.
val_test_transform = Compose(
    [
        Grayscale(num_output_channels=CHANNEL_DIM),
        Resize(INPUT_DIM),
        ToTensor(),
    ]
)


# ============================================================
# DATASET
# ============================================================

class ChestXrayImageFolder(ImageFolder):
    """ImageFolder that excludes the known non-X-ray image."""

    def __init__(self, root, transform=None):
        super().__init__(root=root, transform=transform)

        self.samples = [
            (path, label)
            for path, label in self.samples
            if Path(path).name.lower() != EXCLUDED_FILENAME.lower()
        ]

        # ImageFolder uses these attributes when loading samples
        # and when exposing labels.
        self.imgs = self.samples
        self.targets = [label for _, label in self.samples]


def load_datasets():
    """Load the pre-existing training, validation and test folders."""
    train_dataset = ChestXrayImageFolder(
        DATA_PATH / "training",
        transform=train_transform,
    )

    val_dataset = ChestXrayImageFolder(
        DATA_PATH / "validation",
        transform=val_test_transform,
    )

    test_dataset = ChestXrayImageFolder(
        DATA_PATH / "testing",
        transform=val_test_transform,
    )

    # All splits must use the same class-to-index mapping.
    if not (
        train_dataset.class_to_idx
        == val_dataset.class_to_idx
        == test_dataset.class_to_idx
    ):
        raise ValueError(
            "The class folders must be identical in training, "
            "validation and testing."
        )

    expected_classes = {"normal", "pneumonia"}
    if set(train_dataset.classes) != expected_classes:
        raise ValueError(
            "Expected class folders named 'normal' and 'pneumonia'. "
            f"Found: {train_dataset.classes}"
        )

    return train_dataset, val_dataset, test_dataset


train_dataset, val_dataset, test_dataset = load_datasets()

print("\nDATASET INFORMATION")
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Testing images:", len(test_dataset))
print("Classes:", train_dataset.classes)
print("Class mapping:", train_dataset.class_to_idx)

# The positive class used for recall and ROC AUC.
PNEUMONIA_CLASS_INDEX = train_dataset.class_to_idx["pneumonia"]


# ============================================================
# DATALOADERS
# ============================================================

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# ============================================================
# DATASET CLASS DISTRIBUTION
# ============================================================

def plot_class_distribution(dataset, title, filename):
    """Plot class counts without loading the image files."""
    labels = dataset.targets
    class_counts = [
        labels.count(dataset.class_to_idx[class_name])
        for class_name in dataset.classes
    ]

    plt.figure(figsize=(6, 4))
    plt.bar(dataset.classes, class_counts)
    plt.title(title)
    plt.xlabel("Class")
    plt.ylabel("Number of images")
    plt.tight_layout()
    plt.savefig(FIGURES_PATH / filename, dpi=300, bbox_inches="tight")
    plt.close()


plot_class_distribution(
    train_dataset,
    "Training Dataset Class Distribution",
    "train_dataset_histogram.png",
)

plot_class_distribution(
    val_dataset,
    "Validation Dataset Class Distribution",
    "val_dataset_histogram.png",
)

plot_class_distribution(
    test_dataset,
    "Test Dataset Class Distribution",
    "test_dataset_histogram.png",
)


# ============================================================
# MODEL
# ============================================================

class Group8CNN(nn.Module):
    """CNN with one convolutional layer and one fully connected layer."""

    def __init__(self):
        super().__init__()

        # Input: 1 x 64 x 64
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=4,
            kernel_size=3,
            stride=1,
            padding=1,
        )

        self.relu1 = nn.ReLU()

        # 64 x 64 -> 21 x 21
        self.pool1 = nn.MaxPool2d(
            kernel_size=3,
            stride=3,
        )

        # 4 x 21 x 21 = 1764 features
        self.flatten = nn.Flatten()

        self.fc = nn.Linear(
            in_features=1764,
            out_features=2,
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


model = Group8CNN().to(DEVICE)

num_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nMODEL ARCHITECTURE")
print(model)
print(f"Number of trainable parameters: {num_parameters:,}")


# ============================================================
# LOSS FUNCTION AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def evaluate_loss_and_accuracy(model, dataloader, loss_function):
    """Calculate average loss and accuracy for a data loader."""
    model.eval()

    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = loss_function(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_samples += labels.size(0)

    average_loss = total_loss / total_samples
    accuracy = correct_predictions / total_samples

    return average_loss, accuracy


# ============================================================
# TRAINING WITH EARLY STOPPING
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    loss_function,
    optimizer,
    num_epochs=EPOCHS,
    patience=PATIENCE,
):
    """Train the model and save the weights with the lowest validation loss."""
    train_losses = []
    val_losses = []
    val_accuracies = []

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = loss_function(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        average_train_loss = running_loss / len(train_loader.dataset)

        val_loss, val_accuracy = evaluate_loss_and_accuracy(
            model,
            val_loader,
            loss_function,
        )

        train_losses.append(average_train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Train Loss: {average_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}"
        )

        # Save the model whenever validation loss improves.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            torch.save(model.state_dict(), MODEL_PATH)
            print("  -> Best model saved.")

        else:
            patience_counter += 1
            print(f"  -> No improvement ({patience_counter}/{patience})")

        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch + 1}.")
            print(f"Best validation loss: {best_val_loss:.4f}")
            break

    # Load the best checkpoint, not simply the weights from the last epoch.
    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True,
        )
    )

    model.eval()
    print("\nBest model loaded.")

    return model, train_losses, val_losses, val_accuracies


# ============================================================
# PLOT TRAINING HISTORY
# ============================================================

def plot_training_history(train_losses, val_losses, val_accuracies):
    epochs_plot = range(1, len(train_losses) + 1)

    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.plot(epochs_plot, train_losses, label="Training Loss")
    ax1.plot(epochs_plot, val_losses, label="Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")

    # Show every fifth epoch, as well as the final epoch.
    tick_positions = list(range(1, len(train_losses) + 1, 5))
    if len(train_losses) not in tick_positions:
        tick_positions.append(len(train_losses))
    ax1.set_xticks(tick_positions)

    ax2 = ax1.twinx()
    ax2.plot(
        epochs_plot,
        val_accuracies,
        label="Validation Accuracy",
        linestyle="--",
    )
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1)

    ax1.set_title("Training Evaluation")
    ax1.legend(loc="upper left")
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(
        FIGURES_PATH / "training_evaluation.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

def evaluate_test_set(model, dataloader, loss_function):
    """Evaluate the selected model and report classification metrics."""
    model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = loss_function(outputs, labels)

            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * images.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(
                probabilities[:, PNEUMONIA_CLASS_INDEX].cpu().numpy()
            )

    average_loss = total_loss / len(dataloader.dataset)

    labels_array = np.array(all_labels)
    predictions_array = np.array(all_predictions)
    probabilities_array = np.array(all_probabilities)

    accuracy = np.mean(predictions_array == labels_array)

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)
    print(f"Test Loss: {average_loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\nClassification Report:")
    print(
        classification_report(
            labels_array,
            predictions_array,
            labels=[0, 1],
            target_names=["Normal", "Pneumonia"],
            digits=4,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        labels_array,
        predictions_array,
        labels=[0, 1],
    )

    print("Confusion Matrix:")
    print(matrix)

    # ROC AUC requires both classes to be present in the test set.
    if len(np.unique(labels_array)) == 2:
        auc = roc_auc_score(labels_array, probabilities_array)
        print(f"ROC AUC: {auc:.4f}")
    else:
        auc = None
        print("ROC AUC could not be calculated: only one class is present.")

    # Save the confusion matrix as a figure.
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Normal", "Pneumonia"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix - Test Set")
    plt.tight_layout()
    plt.savefig(
        FIGURES_PATH / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "roc_auc": auc,
        "confusion_matrix": matrix,
    }


# ============================================================
# VISUALIZE LEARNED FILTERS
# ============================================================

def visualize_filters(model):
    filters = model.conv1.weight.detach().cpu()

    fig, axes = plt.subplots(
        1,
        filters.shape[0],
        figsize=(10, 3),
    )

    for index in range(filters.shape[0]):
        axes[index].imshow(filters[index, 0], cmap="gray")
        axes[index].set_title(f"Filter {index + 1}")
        axes[index].axis("off")

    fig.suptitle("Learned Filters from First Convolutional Layer")
    fig.tight_layout()
    fig.savefig(
        FIGURES_PATH / "learned_filters_best_model.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# ============================================================
# VISUALIZE FEATURE MAPS
# ============================================================

def get_first_image_of_class(dataset, class_index):
    """Return the first image in the dataset belonging to a class."""
    for index, label in enumerate(dataset.targets):
        if label == class_index:
            image, _ = dataset[index]
            return image.unsqueeze(0)

    raise ValueError(f"No image found for class index {class_index}.")


def get_feature_maps(model, image):
    image = image.to(DEVICE)

    with torch.no_grad():
        features = model.relu1(model.conv1(image))

    return features.cpu()


def visualize_feature_maps(model, dataset):
    normal_index = dataset.class_to_idx["normal"]
    pneumonia_index = dataset.class_to_idx["pneumonia"]

    normal_image = get_first_image_of_class(dataset, normal_index)
    pneumonia_image = get_first_image_of_class(dataset, pneumonia_index)

    normal_maps = get_feature_maps(model, normal_image)
    pneumonia_maps = get_feature_maps(model, pneumonia_image)

    fig, axes = plt.subplots(2, 5, figsize=(16, 7))

    # Normal image and its four feature maps.
    axes[0, 0].imshow(normal_image[0, 0], cmap="gray")
    axes[0, 0].set_title("Normal - Original")
    axes[0, 0].axis("off")

    for index in range(4):
        axes[0, index + 1].imshow(normal_maps[0, index], cmap="gray")
        axes[0, index + 1].set_title(f"Normal - Feature Map {index + 1}")
        axes[0, index + 1].axis("off")

    # Pneumonia image and its four feature maps.
    axes[1, 0].imshow(pneumonia_image[0, 0], cmap="gray")
    axes[1, 0].set_title("Pneumonia - Original")
    axes[1, 0].axis("off")

    for index in range(4):
        axes[1, index + 1].imshow(pneumonia_maps[0, index], cmap="gray")
        axes[1, index + 1].set_title(
            f"Pneumonia - Feature Map {index + 1}"
        )
        axes[1, index + 1].axis("off")

    fig.suptitle(
        "Feature Maps from First Convolutional Layer: "
        "Normal vs Pneumonia",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(
        FIGURES_PATH / "feature_maps_best_model.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    print("\nStarting model training...")

    trained_model, train_losses, val_losses, val_accuracies = train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
    )

    plot_training_history(
        train_losses,
        val_losses,
        val_accuracies,
    )

    # The test set is used only after model selection is complete.
    test_results = evaluate_test_set(
        trained_model,
        test_loader,
        criterion,
    )

    visualize_filters(trained_model)
    visualize_feature_maps(trained_model, test_dataset)

    print("\nSaved files:")
    print("Model:", MODEL_PATH)
    print("Figures:", FIGURES_PATH.resolve())

    return test_results


if __name__ == "__main__":
    main()
