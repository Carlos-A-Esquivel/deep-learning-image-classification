# CS 4375: Introduction to Machine Learning
## Project 3 — Deep Learning for MNIST and CIFAR-10

Implementation and evaluation of Multilayer Perceptrons (MLPs) and Convolutional Neural Networks (CNNs) on MNIST and CIFAR-10 using PyTorch.

---

## Requirements

- Python 3.10
- PyTorch + Torchvision
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- tqdm

### Environment Setup

Create and activate the Anaconda environment:

```bash
conda create -n cs4375-project3 python=3.10
conda activate cs4375-project3
```

Install PyTorch (CUDA 12.6 / cu124):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

Install remaining dependencies:
```bash
pip install numpy pandas matplotlib scikit-learn tqdm
```

> **GPU (Recommended):** For significantly faster training, use [Google Colab](https://colab.research.google.com/) with a T4 GPU (`Runtime → Change runtime type → GPU`). Training times drop from hours to minutes.

---

## Project Structure

```
project3/
│
├── data/                          # Auto-downloaded by torchvision
│   ├── MNIST/
│   └── cifar-10-batches-py/
│
├── models/
│   ├── mlp.py                     # MLP architecture (shallow, medium, deep)
│   └── cnn.py                     # CNN architecture (simple, enhanced)
│
├── utils/
│   ├── data_loader.py             # Dataset loading, transforms, train/val splits
│   └── trainer.py                 # Training loop, validation, early stopping
│
├── experiments/
│   ├── mlp_experiments.py         # MLP hyperparameter search and evaluation
│   └── cnn_experiments.py         # CNN hyperparameter search and evaluation
│
├── results/
│   ├── mlp_results.csv            # Final MLP results
│   └── cnn_results.csv            # Final CNN results
│
├── main.py                        # Entry point
├── config.py                      # Global constants and hyperparameter ranges
└── README.md
```

---

## How to Run

All commands must be run from the **project root directory**.

### Run MLP experiments only:
```bash
python main.py mlp
```

### Run CNN experiments only:
```bash
python main.py cnn
```

### Run all experiments:
```bash
python main.py both
```

Results are automatically saved to `./results/mlp_results.csv` and `./results/cnn_results.csv`.

---

## Reproducibility

A fixed random seed of `42` is applied at the start of every experiment run across PyTorch, NumPy, and Python's built-in `random` module. The train/validation split uses a seeded `torch.Generator` to ensure the same split every run.

To reproduce results exactly, run experiments with the same seed and hardware. GPU vs CPU may produce minor floating-point differences.

---

## Dataset Splits

| Dataset  | Train  | Validation | Test  |
|----------|--------|------------|-------|
| MNIST    | 50,000 | 10,000     | 10,000|
| CIFAR-10 | 45,000 | 5,000      | 10,000|

Datasets are downloaded automatically to `./data/` on first run via `torchvision.datasets`.

**Normalization:**
- MNIST: `mean=(0.1307,)`, `std=(0.3081,)`
- CIFAR-10: `mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2470, 0.2435, 0.2616)`

---

## Model Architectures

### Part 1: MLPs

All MLPs use `ReLU` activations, `Dropout` regularization, and output raw logits (no softmax).

| Architecture | Hidden Layers              |
|--------------|----------------------------|
| Shallow      | `[128]`                    |
| Medium       | `[512, 256, 128]`          |
| Deep         | `[256, 256, 128, 128, 64]` |

### Part 2: CNNs

All CNNs use 3×3 filters, stride=1, padding=1, `BatchNorm2d` after each conv layer, `MaxPool2d(2,2)` for downsampling, and a single fully connected output layer.

| Architecture | Filters           |
|--------------|-------------------|
| Simple       | `[8, 8]`          |
| Enhanced     | `[16, 32, 64]`    |

---

## Hyperparameter Search

### MLP — 11 configurations per architecture

| Hyperparameter | Values Explored         |
|----------------|-------------------------|
| Learning Rate  | 0.01, 0.001, 0.0001     |
| Batch Size     | 32, 64, 128             |
| Optimizer      | SGD, Adam               |
| Dropout        | 0.2, 0.5                |

### CNN — 13 configurations per architecture

| Hyperparameter | Values Explored         |
|----------------|-------------------------|
| Learning Rate  | 0.01, 0.001, 0.0001     |
| Batch Size     | 32, 64, 128             |
| Optimizer      | Adam (fixed)            |
| Weight Decay   | 0, 1e-4, 5e-3           |

Best model per architecture is selected by validation accuracy, retrained on the full train+validation set, then evaluated once on the test set.

---

## Results

### MLP — MNIST

| Architecture | LR     | Batch | Optimizer | Dropout | Val Acc | Test Acc | Runtime (s) |
|--------------|--------|-------|-----------|---------|---------|----------|-------------|
| Shallow      | 0.001  | 64    | Adam      | 0.2     | 0.9774  | 0.9781   | 798.73      |
| Medium       | 0.001  | 32    | Adam      | 0.2     | 0.9816  | 0.9826   | 509.38      |
| Deep         | 0.001  | 64    | Adam      | 0.2     | 0.9817  | 0.9840   | 810.92      |

### MLP — CIFAR-10

| Architecture | LR     | Batch | Optimizer | Dropout | Val Acc | Test Acc | Runtime (s) |
|--------------|--------|-------|-----------|---------|---------|----------|-------------|
| Shallow      | 0.0001 | 64    | Adam      | 0.2     | 0.5420  | 0.5361   | 1366.32     |
| Medium       | 0.0001 | 64    | Adam      | 0.2     | 0.5724  | 0.5731   | 1414.63     |
| Deep         | 0.0001 | 32    | Adam      | 0.2     | 0.5634  | 0.5640   | 1602.43     |

### CNN — MNIST

| Architecture | LR    | Batch | Weight Decay | Val Acc | Test Acc | Runtime (s) |
|--------------|-------|-------|--------------|---------|----------|-------------|
| Simple       | 0.001 | 128   | 0            | 0.9859  | 0.9854   | 1086.93     |
| Enhanced     | 0.001 | 32    | 1e-4         | 0.9924  | 0.9925   | 256.29      |

### CNN — CIFAR-10

| Architecture | LR    | Batch | Weight Decay | Val Acc | Test Acc | Runtime (s) |
|--------------|-------|-------|--------------|---------|----------|-------------|
| Simple       | 0.001 | 64    | 1e-4         | 0.6552  | 0.6437   | 639.89      |
| Enhanced     | 0.001 | 64    | 5e-3         | 0.7590  | 0.7363   | 366.10      |

---

## Configuration

Key constants in `config.py`:

| Constant               | Value                    | Description                          |
|------------------------|--------------------------|--------------------------------------|
| `SEED`                 | 42                       | Global random seed                   |
| `DEVICE`               | auto (cuda or cpu)       | Training device                      |
| `NUM_EPOCHS`           | 50                       | Max training epochs                  |
| `EARLY_STOPPING_PATIENCE` | 5                     | Epochs without improvement before stopping |
| `KERNEL_SIZE`          | 3                        | CNN filter size                      |
| `STRIDE`               | 1                        | CNN stride                           |
| `PADDING`              | 1                        | CNN padding (preserves spatial dims) |
| `DATA_FOLDER_PATH`     | `./data`                 | Dataset download location            |
| `NUM_WORKERS`          | 0 (CPU) / 2 (GPU)        | DataLoader worker threads            |
