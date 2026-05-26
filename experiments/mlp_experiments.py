import torch
import random
import csv
import os
import numpy as np
from torch.utils.data import ConcatDataset, DataLoader
from config import SEED, DEVICE, NUM_WORKERS
from models.mlp import MLP
from utils.data_loader import get_dataloaders
from utils.trainer import train, evaluate_model

architectures = {
    'shallow': [128],
    'medium': [512, 256, 128],
    'deep': [256, 256, 128, 128, 64]
}

configurations = [
    {"lr": 0.01,   "batch_size": 32,  "optimizer": "SGD",  "dropout": 0.2},
    {"lr": 0.01,   "batch_size": 64,  "optimizer": "SGD",  "dropout": 0.2},
    {"lr": 0.01,   "batch_size": 128, "optimizer": "SGD",  "dropout": 0.5},
    {"lr": 0.001,  "batch_size": 32,  "optimizer": "SGD",  "dropout": 0.2},
    {"lr": 0.001,  "batch_size": 64,  "optimizer": "SGD",  "dropout": 0.5},
    {"lr": 0.001,  "batch_size": 32,  "optimizer": "Adam", "dropout": 0.2},
    {"lr": 0.001,  "batch_size": 64,  "optimizer": "Adam", "dropout": 0.2},
    {"lr": 0.001,  "batch_size": 128, "optimizer": "Adam", "dropout": 0.5},
    {"lr": 0.0001, "batch_size": 32,  "optimizer": "Adam", "dropout": 0.2},
    {"lr": 0.0001, "batch_size": 64,  "optimizer": "Adam", "dropout": 0.2},
    {"lr": 0.0001, "batch_size": 128, "optimizer": "Adam", "dropout": 0.5},
]

def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

def run_mlp_experiments():
    set_seed()
    os.makedirs('./results', exist_ok=True)

    final_results = []

    for dataset_name in ["MNIST", "CIFAR10"]:
        
        print(f"\n{'=' * 60}")
        print(f"  Dataset: {dataset_name}")
        print(f"{'=' * 60}")

        for arch_name, hidden_layers in architectures.items():

            print(f"\n  Architecture: {arch_name} — {hidden_layers}")
            print(f"  {'-' * 50}")

            config_results = []

            for config in configurations:
                lr         = config["lr"]
                batch_size = config["batch_size"]
                optimizer  = config["optimizer"]
                dropout    = config["dropout"]
                # get loaders
                train_loader, val_loader, test_loader, metadata = get_dataloaders(
                    dataset_name=dataset_name,
                    batch_size=batch_size
                )

                # instantiate model
                model = MLP(
                    input_size=metadata["input_size"],
                    hidden_layers=hidden_layers,
                    dropout=dropout,
                    num_classes=metadata["num_classes"]
                ).to(DEVICE)
                # train
                val_accuracy, runtime, best_epoch = train(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    optimizer_name=optimizer,
                    lr=lr,
                    weight_decay=0  # MLPs use dropout, not weight decay
                )

                print(f"    LR={lr} | Batch={batch_size} | Opt={optimizer} | "
                      f"Dropout={dropout} → Val Acc={val_accuracy:.4f} "
                      f"(epoch {best_epoch}, {runtime:.1f}s)")

                # store results
                config_results.append({
                    "dataset":      dataset_name,
                    "architecture": arch_name,
                    "lr":           lr,
                    "batch_size":   batch_size,
                    "optimizer":    optimizer,
                    "dropout":      dropout,
                    "val_accuracy": val_accuracy,
                    "best_epoch":   best_epoch,
                    "runtime":      round(runtime, 2),
                    # Keep these so we can reuse them for the final retrain
                    "_train_dataset": train_loader.dataset,
                    "_val_dataset":   val_loader.dataset,
                    "_test_loader":   test_loader,
                    "_metadata":      metadata
                })
            
            # select best config
            best = max(config_results, key=lambda r: r["val_accuracy"])

            print(f"\n  Best config for {arch_name} on {dataset_name}:")
            print(f"    LR={best['lr']} | Batch={best['batch_size']} | "
                  f"Opt={best['optimizer']} | Dropout={best['dropout']} | "
                  f"Val Acc={best['val_accuracy']:.4f}")

            # retrain on full data
            full_dataset = ConcatDataset([best["_train_dataset"], best["_val_dataset"]])
            full_train_loader = DataLoader(
                full_dataset,
                batch_size=best["batch_size"],
                shuffle=True,
                num_workers=NUM_WORKERS
            )
            test_loader = best["_test_loader"]
            metadata    = best["_metadata"]

            final_model = MLP(
                input_size=metadata["input_size"],
                hidden_layers=hidden_layers,
                dropout=best["dropout"],
                num_classes=metadata["num_classes"]
            ).to(DEVICE)

            # Get a fresh val_loader for early stopping reference during retrain
            _, val_loader_ref, _, _ = get_dataloaders(
                dataset_name=dataset_name,
                batch_size=best["batch_size"]
            )

            _, retrain_runtime, _ = train(
                model=final_model,
                train_loader=full_train_loader,
                val_loader=val_loader_ref,
                optimizer_name=best["optimizer"],
                lr=best["lr"],
                weight_decay=0
            )

            # evaluate on test
            test_accuracy = evaluate_model(final_model, test_loader)

            print(f"  Final Test Accuracy: {test_accuracy:.4f}")

            # store final result
            final_results.append({
                "dataset":       dataset_name,
                "architecture":  arch_name,
                "lr":            best["lr"],
                "batch_size":    best["batch_size"],
                "optimizer":     best["optimizer"],
                "dropout":       best["dropout"],
                "val_accuracy":  round(best["val_accuracy"], 4),
                "test_accuracy": round(test_accuracy, 4),
                "runtime":       round(retrain_runtime, 2),
                "best_epoch":    best["best_epoch"]
            })

    # save results to CSV
    output_path = "./results/mlp_results.csv"
    fieldnames = [
        "dataset", "architecture", "lr", "batch_size",
        "optimizer", "dropout", "val_accuracy", "test_accuracy",
        "runtime", "best_epoch"
    ]

    with open(output_path, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(final_results)

    print(f"\nResults saved to {output_path}")

if __name__ == "__main__":
    run_mlp_experiments()
