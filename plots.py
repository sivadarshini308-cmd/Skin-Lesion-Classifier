# src/plots.py
# Purpose: reusable plotting functions (training curves and confusion matrices).

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_history(csv_path, title, out_path):
    """Draw accuracy and loss curves from the training log (CSV)."""
    h = pd.read_csv(csv_path)
    epochs = h["epoch"] + 1
    best_epoch = int(h["val_loss"].idxmin()) + 1

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, h["accuracy"], label="Training accuracy")
    axes[0].plot(epochs, h["val_accuracy"], label="Validation accuracy")
    axes[0].set_title(f"{title} - Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")

    axes[1].plot(epochs, h["loss"], label="Training loss")
    axes[1].plot(epochs, h["val_loss"], label="Validation loss")
    axes[1].set_title(f"{title} - Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")

    for ax in axes:
        ax.axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch ({best_epoch})")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_confusion_matrix(cm, labels, title, out_path):
    """Draw the confusion matrix twice: raw counts and row-normalized (recall per class)."""
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels,
                yticklabels=labels, ax=axes[0])
    axes[0].set_title(f"{title} - counts")

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_title(f"{title} - share of each true class (recall)")

    for ax in axes:
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()