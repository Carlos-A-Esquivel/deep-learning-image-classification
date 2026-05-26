import time
import copy
import torch
from torch import nn 
from config import DEVICE, NUM_EPOCHS, EARLY_STOPPING_PATIENCE

def train(model, train_loader, val_loader, optimizer_name, lr, weight_decay):
    # Define loss function
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # Instantiate optimizer
    if optimizer_name == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f'Optimizer {optimizer_name} is not supported')

    # Initialize early stopping
    best_val_accuracy = 0.0
    best_model_weights = copy.deepcopy(model.state_dict())
    best_epoch = 0
    patience_counter = 0
    stop_training = False

    # Start timer
    start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        # Train phase
        model.train()
        for images, labels in train_loader:
            # Move to device
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            # Zero grads, forward, loss, backward, step
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # Validation phase
        model.eval()
        with torch.no_grad():
            # Compute val loss and accuracy
            val_correct = 0
            val_total = 0
            val_loss = 0.0

            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item()

                # Predicted class is the index with the highest logit
                _, predicted = torch.max(outputs, dim=1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

            val_accuracy = val_correct / val_total

            print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
                    f"Val Loss: {val_loss / len(val_loader):.4f} "
                    f"Val Accuracy: {val_accuracy:.4f}")

        # Early stopping check
        if val_accuracy > best_val_accuracy:
            # Improved — save weights and reset patience
            best_val_accuracy = val_accuracy
            best_model_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            patience_counter = 0
        else:
            # No improvement — increment patience
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping at epoch {epoch + 1} "
                    f"(no improvement for {EARLY_STOPPING_PATIENCE} epochs)")
                break

    # Reload best weights
    model.load_state_dict(best_model_weights)

    runtime = time.time() - start_time

    # Return best_val_accuracy, runtime, best_epoch
    return best_val_accuracy, runtime, best_epoch


def evaluate_model(model, loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)

            # Predicted class is the index with the highest logit
            _, predicted = torch.max(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return correct / total
