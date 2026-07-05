from pathlib import Path

import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, random_split


def get_transforms(config: dict):
    mean = config["images"]["mean"]
    std = config["images"]["std"]
    train_transform = T.Compose([
        T.RandomRotation(10),
        T.RandomAffine(0, translate=(0.1, 0.1)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    val_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train_transform, val_transform


def create_dataloaders(config: dict, data_dir: str = "data"):
    train_transform, val_transform = get_transforms(config)
    data_path = Path(data_dir)

    full_train = torchvision.datasets.MNIST(
        root=data_path, train=True, download=True, transform=train_transform,
    )
    test_dataset = torchvision.datasets.MNIST(
        root=data_path, train=False, download=True, transform=val_transform,
    )

    train_size = int(0.85 * len(full_train))
    val_size = len(full_train) - train_size
    train_dataset, val_dataset = random_split(full_train, [train_size, val_size])

    batch_size = config["training"]["batch_size"]
    num_workers = config["training"]["num_workers"]
    pin_memory = config["training"]["pin_memory"]

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
    )

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    return train_loader, val_loader, test_loader
