import csv
import json
from pathlib import Path


class TrainingLogger:
    def __init__(self, model_name: str, log_dir: str = "results/logs"):
        self.model_name = model_name
        self.log_path = Path(log_dir) / model_name
        self.log_path.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_path / "training.csv"
        self.history = []

        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "val_accuracy", "learning_rate"])

    def log_epoch(self, epoch: int, train_loss: float, val_loss: float,
                  val_accuracy: float, lr: float):
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_accuracy": round(val_accuracy, 4),
            "learning_rate": lr,
        }
        self.history.append(row)
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([row["epoch"], row["train_loss"], row["val_loss"],
                             row["val_accuracy"], row["learning_rate"]])
        print(f"  Epoch {epoch}: train_loss={row['train_loss']:.4f}, "
              f"val_loss={row['val_loss']:.4f}, val_acc={row['val_accuracy']:.4f}")

    def save_final_metrics(self, metrics: dict):
        path = self.log_path / "final_metrics.json"
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2, default=str)

    def get_history(self) -> list:
        return self.history
