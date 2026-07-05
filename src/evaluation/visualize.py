import numpy as np
import matplotlib.pyplot as plt


MODEL_COLORS = {
    "mlp": "#1f77b4",
    "cnn": "#ff7f0e",
    "resnet": "#2ca02c",
    "vgg": "#d62728",
    "mobilenet": "#9467bd",
}

MODEL_LABELS = {
    "mlp": "MLP",
    "cnn": "CNN (LeNet)",
    "resnet": "ResNet",
    "vgg": "VGG",
    "mobilenet": "MobileNet",
}


def plot_training_curves(history, model_name, save_path=None):
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_acc = [h["val_accuracy"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    color = MODEL_COLORS.get(model_name, "#333333")
    label = MODEL_LABELS.get(model_name, model_name)

    ax1.plot(epochs, train_loss, "-o", color=color, label="Train Loss")
    ax1.plot(epochs, val_loss, "-s", color=color, alpha=0.6, label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"{label} - Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, val_acc, "-o", color=color)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title(f"{label} - Validation Accuracy")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_train_val_combined(history, model_name, save_path=None):
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_acc = [h["val_accuracy"] for h in history]

    fig, ax1 = plt.subplots(figsize=(8, 5))
    label = MODEL_LABELS.get(model_name, model_name)
    color = MODEL_COLORS.get(model_name, "#333333")

    ax1.plot(epochs, train_loss, "-o", color=color, label="Train Loss")
    ax1.plot(epochs, val_loss, "-s", color="gray", label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(epochs, val_acc, "--^", color="green", label="Val Accuracy")
    ax2.set_ylabel("Accuracy")
    ax2.legend(loc="upper right")

    plt.title(f"{label} - Train/Val Combined")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_metrics_bar(metrics, model_name, save_path=None):
    label = MODEL_LABELS.get(model_name, model_name)
    color = MODEL_COLORS.get(model_name, "#333333")
    names = ["Accuracy", "Precision", "Recall", "F1-score"]
    values = [metrics["accuracy"], metrics["precision"], metrics["recall"], metrics["f1"]]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, values, color=color, alpha=0.8)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{v:.4f}", ha="center", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"{label} - Metrics")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_per_class_accuracy(metrics, model_name, save_path=None):
    label = MODEL_LABELS.get(model_name, model_name)
    color = MODEL_COLORS.get(model_name, "#333333")
    per_class = metrics["per_class_accuracy"]
    classes = list(per_class.keys())
    accs = list(per_class.values())

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(classes, accs, color=color, alpha=0.8)
    for bar, v in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Digit")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{label} - Per-Class Accuracy")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_confusion_matrix(metrics, model_name, save_path=None):
    label = MODEL_LABELS.get(model_name, model_name)
    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(f"{label} - Confusion Matrix")
    fig.colorbar(im, ax=ax)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=8)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_results_table(metrics, model_name, save_path=None):
    label = MODEL_LABELS.get(model_name, model_name)
    fig, ax = plt.subplots(figsize=(6, 2))
    ax.axis("off")
    table_data = [
        ["Accuracy", f"{metrics['accuracy']:.4f}"],
        ["Precision", f"{metrics['precision']:.4f}"],
        ["Recall", f"{metrics['recall']:.4f}"],
        ["F1-score", f"{metrics['f1']:.4f}"],
    ]
    table = ax.table(cellText=table_data, colLabels=["Metric", "Value"],
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.5)
    ax.set_title(f"{label} - Results Summary", pad=20)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_dataset_stats(train_loader, val_loader, test_loader, save_path=None):
    sizes = [len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset)]
    labels = ["Train", "Validation", "Test"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.bar(labels, sizes, color=["#2196F3", "#FF9800", "#4CAF50"])
    for i, v in enumerate(sizes):
        ax1.text(i, v + 100, str(v), ha="center", fontsize=11)
    ax1.set_title("Dataset Split Sizes")
    ax1.set_ylabel("Samples")
    ax1.grid(axis="y", alpha=0.3)

    # Class distribution from train
    all_labels_list = []
    for _, labels in train_loader:
        all_labels_list.extend(labels.numpy())
    unique, counts = np.unique(all_labels_list, return_counts=True)
    ax2.bar([str(u) for u in unique], counts, color="#2196F3", alpha=0.8)
    ax2.set_title("Train Class Distribution")
    ax2.set_xlabel("Digit")
    ax2.set_ylabel("Count")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_sample_images(data_loader, n=16, save_path=None):
    images, labels = next(iter(data_loader))
    n = min(n, len(images))
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(8, 2 * rows))
    axes = axes.flatten()
    mean, std = 0.1307, 0.3081
    for i in range(n):
        img = images[i].squeeze().numpy() * std + mean
        axes[i].imshow(img, cmap="gray")
        axes[i].set_title(f"Label: {labels[i].item()}")
        axes[i].axis("off")
    for i in range(n, len(axes)):
        axes[i].axis("off")
    plt.suptitle("Sample Images from MNIST", fontsize=14)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
