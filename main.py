import argparse

from src.utils.config import load_config
from src.dataset.mnist_dataset import create_dataloaders
from src.models import create_mlp, create_cnn, create_resnet, create_vgg, create_mobilenet
from src.training.train import train_model
from src.evaluation.metrics import evaluate_model


MODEL_FACTORIES = {
    "mlp": create_mlp,
    "cnn": create_cnn,
    "resnet": create_resnet,
    "vgg": create_vgg,
    "mobilenet": create_mobilenet,
}


def train_single(model_name: str, config: dict):
    train_loader, val_loader, test_loader = create_dataloaders(
        config, data_dir=config["data"]["data_dir"],
    )
    model = MODEL_FACTORIES[model_name](config)
    model, logger = train_model(model, train_loader, val_loader, config, model_name)
    metrics = evaluate_model(model, test_loader, class_names=config["data"]["classes"])
    return metrics


def main():
    parser = argparse.ArgumentParser(description="MNIST Classification")
    parser.add_argument("--train", choices=list(MODEL_FACTORIES.keys()),
                        help="Train a specific model")
    parser.add_argument("--run-all", action="store_true",
                        help="Train all 5 models sequentially")
    parser.add_argument("--config", default="configs/config.yaml",
                        help="Path to config file")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.train:
        train_single(args.train, config)
    elif args.run_all:
        results = {}
        for name in MODEL_FACTORIES:
            print(f"\n{'=' * 60}")
            print(f"Training {name.upper()}")
            print(f"{'=' * 60}")
            results[name] = train_single(name, config)
        print(f"\n{'=' * 60}")
        print("All models trained. Results:")
        for name, m in results.items():
            print(f"  {name:12s} | Acc: {m['accuracy']:.4f} | F1: {m['f1']:.4f}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
