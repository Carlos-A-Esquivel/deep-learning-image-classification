import torch
from config import SEED, NUM_WORKERS, DATA_FOLDER_PATH
import torchvision.transforms as transforms
from torchvision.datasets import MNIST, CIFAR10
from torch.utils.data import DataLoader, random_split

# Compose pipeline
def get_transforms(dataset_name):
    if dataset_name == 'MNIST':
        # Define transformations for MNIST
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    
    elif dataset_name == 'CIFAR10':
        # Define transformations for CIFAR-10
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
        ])
    
    else:
        raise ValueError(f'Unsupported dataset: {dataset_name}')

# 
def get_dataloaders(dataset_name, batch_size):
    # Load train and test dataset
    if dataset_name == 'MNIST':
        # Load the original training dataset
        original_train_dataset = MNIST(root=DATA_FOLDER_PATH, train=True, download=True, transform=get_transforms(dataset_name))

        # Define the new split sizes
        train_size = 50000
        val_size = 10000

        # Perform random split
        train_dataset, validation_dataset = random_split(
            original_train_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(SEED)
        )

        # Load test dataset
        test_dataset = MNIST(root=DATA_FOLDER_PATH, train=False, download=True, transform=get_transforms(dataset_name))

        # Wrap in DataLoaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS)
        validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)

        # Metadata for MNIST
        metadata = {'input_size': 784, 'input_channels': 1, 'input_height': 28, 'input_width': 28, 'num_classes': 10}

        return train_loader, validation_loader, test_loader, metadata

    elif dataset_name == 'CIFAR10':
        # Load the original training dataset
        original_train_dataset = CIFAR10(root=DATA_FOLDER_PATH, train=True, download=True, transform=get_transforms(dataset_name))

        # Define the new split sizes
        train_size = 45000
        val_size = 5000

        # Perform random split
        train_dataset, validation_dataset = random_split(
            original_train_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(SEED)
        )

        # Load test dataset
        test_dataset = CIFAR10(root=DATA_FOLDER_PATH, train=False, download=True, transform=get_transforms(dataset_name))

        # Wrap in DataLoaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS)
        validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)

        # Metadata for CIFAR-10
        metadata = {'input_size': 3072, 'input_channels': 3, 'input_height': 32, 'input_width': 32, 'num_classes': 10}

        return train_loader, validation_loader, test_loader, metadata

    else:
        raise ValueError(f'Unsupported dataset: {dataset_name}')