import time

import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR

from .logger import TrainingLogger


def _get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _create_optimizer(model, config):
    opt_name = config["training"]["optimizer"].lower()
    lr = config["training"]["learning_rate"]
    wd = config["training"]["weight_decay"]
    if opt_name == "adam":
        return Adam(model.parameters(), lr=lr, weight_decay=wd)
    return SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)


def _create_scheduler(optimizer, config):
    sched_cfg = config["training"]["scheduler"]
    return CosineAnnealingLR(
        optimizer, T_max=sched_cfg["T_max"], eta_min=sched_cfg["eta_min"],
    )


def train_model(model, train_loader, val_loader, config, model_name: str):
    device = _get_device()
    print(f"\nОбучение {model_name} на {device}")
    print(f"Параметров модели: {sum(p.numel() for p in model.parameters()):,}")

    model = model.to(device)
    optimizer = _create_optimizer(model, config)
    scheduler = _create_scheduler(optimizer, config)
    criterion = nn.CrossEntropyLoss()
    logger = TrainingLogger(model_name, config["logging"]["log_dir"])

    epochs = config["training"]["epochs"]
    best_val_loss = float("inf")
    best_model_state = None
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # --- Train ---
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
        train_loss = total_loss / len(train_loader.dataset)

        # --- Validate ---
        model.eval()
        val_loss_total = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss_total += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        val_loss = val_loss_total / len(val_loader.dataset)
        val_acc = correct / total

        lr = optimizer.param_groups[0]["lr"]
        logger.log_epoch(epoch, train_loss, val_loss, val_acc, lr)
        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()

    elapsed = time.time() - start_time
    print(f"  Обучение завершено за {elapsed:.1f} сек")

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return model, logger
