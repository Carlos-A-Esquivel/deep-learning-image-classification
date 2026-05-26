import torch
import random
import csv
import os
import numpy as np
from torch.utils.data import ConcatDataset, DataLoader
from config import SEED, DEVICE, NUM_WORKERS
from models.cnn import CNN
from utils.data_loader import get_dataloaders
from utils.trainer import train, evaluate_model

architectures = {
    "simple":   [8, 8],
    "enhanced": [16, 32, 64]
}

configurations = [
    {"lr": 0.001, "batch_size": 64, "weight_decay": 0},
    {"lr": 0.001, "batch_size": 32, "weight_decay": 0},
    {"lr": 0.001, "batch_size": 128, "weight_decay": 0},
    {"lr": 0.001, "batch_size": 64, "weight_decay": 1e-4},
    {"lr": 0.001, "batch_size": 32, "weight_decay": 1e-4},
    {"lr": 0.001, "batch_size": 128, "weight_decay": 1e-4},
    {"lr": 0.001, "batch_size": 64, "weight_decay": 5e-3},
    {"lr": 0.001, "batch_size": 32, "weight_decay": 5e-3},
    {"lr": 0.0001, "batch_size": 64, "weight_decay": 0},
    {"lr": 0.0001, "batch_size": 64, "weight_decay": 1e-4},
    {"lr": 0.0001, "batch_size": 64, "weight_decay": 5e-3},
    {"lr": 0.01, "batch_size": 64, "weight_decay": 0},
    {"lr": 0.01, "batch_size": 64, "weight_decay": 1e-4},
]

def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

def run_cnn_experiments():
    set_seed()
    os.makedirs('./results', exist_ok=True)

    final_results = []

    for dataset_name in ["MNIST", "CIFAR10"]:

        print(f"\n{'=' * 60}")
        print(f"  Dataset: {dataset_name}")
        print(f"{'=' * 60}")

        for arch_name, filters in architectures.items():

            print(f"\n  Architecture: {arch_name} — filters {filters}")
            print(f"  {'-' * 50}")

            config_results = []

            for config in configurations:
                lr           = config["lr"]
                batch_size   = config["batch_size"]
                weight_decay = config["weight_decay"]

                # Get loaders + metadata
                train_loader, val_loader, test_loader, metadata = get_dataloaders(
                    dataset_name=dataset_name,
                    batch_size=batch_size
                )

                # Instantiate model
                model = CNN(
                    in_channels=metadata["input_channels"],
                    input_height=metadata["input_height"],
                    input_width=metadata["input_width"],
                    filters=filters,
                    num_classes=metadata["num_classes"]
                ).to(DEVICE)

                # Train (Adam fixed per spec)
                val_accuracy, runtime, best_epoch = train(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    optimizer_name="Adam",
                    lr=lr,
                    weight_decay=weight_decay
                )

                print(f"    LR={lr} | Batch={batch_size} | "
                      f"WD={weight_decay} → Val Acc={val_accuracy:.4f} "
                      f"(epoch {best_epoch}, {runtime:.1f}s)")

                # Store config result
                config_results.append({
                    "dataset":        dataset_name,
                    "architecture":   arch_name,
                    "lr":             lr,
                    "batch_size":     batch_size,
                    "weight_decay":   weight_decay,
                    "val_accuracy":   val_accuracy,
                    "best_epoch":     best_epoch,
                    "runtime":        round(runtime, 2),
                    "_train_dataset": train_loader.dataset,
                    "_val_dataset":   val_loader.dataset,
                    "_test_loader":   test_loader,
                    "_metadata":      metadata
                })

            # Select best config by val accuracy
            best = max(config_results, key=lambda r: r["val_accuracy"])

            print(f"\n  Best config for {arch_name} on {dataset_name}:")
            print(f"    LR={best['lr']} | Batch={best['batch_size']} | "
                  f"WD={best['weight_decay']} | "
                  f"Val Acc={best['val_accuracy']:.4f}")

            # Retrain on full training + validation data
            full_dataset = ConcatDataset([best["_train_dataset"], best["_val_dataset"]])
            full_train_loader = DataLoader(
                full_dataset,
                batch_size=best["batch_size"],
                shuffle=True,
                num_workers=NUM_WORKERS
            )
            test_loader = best["_test_loader"]
            metadata    = best["_metadata"]

            final_model = CNN(
                in_channels=metadata["input_channels"],
                input_height=metadata["input_height"],
                input_width=metadata["input_width"],
                filters=filters,
                num_classes=metadata["num_classes"]
            ).to(DEVICE)

            # Get fresh val_loader for early stopping reference during retrain
            _, val_loader_ref, _, _ = get_dataloaders(
                dataset_name=dataset_name,
                batch_size=best["batch_size"]
            )

            _, retrain_runtime, _ = train(
                model=final_model,
                train_loader=full_train_loader,
                val_loader=val_loader_ref,
                optimizer_name="Adam",
                lr=best["lr"],
                weight_decay=best["weight_decay"]
            )

            # Evaluate on test set
            test_accuracy = evaluate_model(final_model, test_loader)

            print(f"  Final Test Accuracy: {test_accuracy:.4f}")

            # Store final result (maps to Tables 3 & 4 in report)
            final_results.append({
                "dataset":       dataset_name,
                "architecture":  arch_name,
                "lr":            best["lr"],
                "batch_size":    best["batch_size"],
                "weight_decay":  best["weight_decay"],
                "val_accuracy":  round(best["val_accuracy"], 4),
                "test_accuracy": round(test_accuracy, 4),
                "runtime":       round(retrain_runtime, 2),
                "best_epoch":    best["best_epoch"]
            })

    # Save results to CSV
    output_path = "./results/cnn_results.csv"
    fieldnames = [
        "dataset", "architecture", "lr", "batch_size",
        "weight_decay", "val_accuracy", "test_accuracy",
        "runtime", "best_epoch"
    ]

    with open(output_path, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(final_results)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    run_cnn_experiments()