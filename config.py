import torch

# Random seed for reproducibility
SEED = 42

# Device selection
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training Constants
NUM_EPOCHS = 50
# Same hyperparameters for both models
BATCH_SIZES = [32, 64, 128]
LEARNING_RATES = [0.01, 0.001, 0.0001]

# Dropout rates for MLP
DROPOUT_RATES = [0.2, 0.5]

# Optimizer options for MLP
OPTIMIZERS = ["SGD", "Adam"]

# Weight decays for CNN
WEIGHT_DECAYS = [0, 1e-4, 5e-3]

# Data folder path
DATA_FOLDER_PATH = "./data"

# Early stopping patience
EARLY_STOPPING_PATIENCE = 5

# Number of workers based on cpu or gpu
NUM_WORKERS = 0 if DEVICE == 'cpu' else 2

# Kernel size, stride, and padding for for cnn
KERNEL_SIZE = 3
STRIDE = 1
PADDING = 1
