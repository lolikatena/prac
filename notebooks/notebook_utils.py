import sys
import json
import gc
from pathlib import Path

import torch
import numpy as np


def setup_paths():
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    return project_root


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Device: Apple MPS")
    else:
        device = torch.device("cpu")
        print("Device: CPU")
    return device


def cleanup_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("GPU memory cleaned up")


def to_serializable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_results(metrics, history, model_name, results_dir="results"):
    results_path = Path(results_dir) / model_name
    results_path.mkdir(parents=True, exist_ok=True)

    metrics_serializable = json.loads(
        json.dumps(metrics, default=to_serializable)
    )
    with open(results_path / "metrics.json", "w") as f:
        json.dump(metrics_serializable, f, indent=2)

    with open(results_path / "history.json", "w") as f:
        json.dump(history, f, indent=2, default=to_serializable)

    print(f"Results saved to {results_path}")


def print_model_summary(model, model_name):
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'=' * 50}")
    print(f"Model: {model_name}")
    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"{'=' * 50}")
