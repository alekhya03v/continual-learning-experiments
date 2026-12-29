import os
import time
import torch
import torch.nn as nn
from ewc import ewc_penalty

epochs = 5
ewc_lambda = 50.0


def evaluate(model, loader, device):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = outputs.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total


def train_task(model,
               train_loader,
               optimizer,
               device,
               task_name,
               test_loaders,
               checkpoint_dir,
               old_models=None,
               fishers=None):
    """
    Trains one task with optional EWC regularization.

    Args:
        model: current neural network
        train_loader: dataloader for current task training data
        optimizer: optimizer
        device: cuda/cpu
        task_name: current task name (e.g. 'mnist')
        test_loaders: list of test loaders for all seen tasks
        checkpoint_dir: directory where checkpoint for this task will be stored
        old_models: list of previous task model state_dicts
        fishers: list of fisher dictionaries corresponding to old_models

    Returns:
        losses: list of epoch training losses
        accuracies: list of per-epoch per-task test accuracies
    """

    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, f"{task_name}.pt")

    start_epoch = 0
    total_time = 0.0
    losses = []
    accuracies = []

    ########################################
    # LOAD CHECKPOINT IF PRESENT
    ########################################
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)

        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])

        start_epoch = checkpoint["epoch"] + 1
        total_time = checkpoint["total_time"]
        losses = checkpoint["losses"]
        accuracies = checkpoint["accuracies"]

        # print previous epochs in same format
        for e in range(start_epoch):
            print(f"\nEPOCH {e+1}/{epochs}")
            print(f"Training Loss: {losses[e]:.4f}")
            print("--- EVALUATION ON TEST TASKS ---")
            for task_id, acc in enumerate(accuracies[e]):
                print(f"Task {task_id} Test Accuracy: {acc:.2f}%")

    ########################################
    # IF TASK ALREADY COMPLETED
    ########################################
    if start_epoch >= epochs:
        print(f"\nTraining for task '{task_name}' already completed.")
        print(f"Final Training Loss: {losses[-1]:.4f}")
        print("Final Test Accuracy on Evaluated Tasks:")
        for task_id, acc in enumerate(accuracies[-1]):
            print(f"Task {task_id} Test Accuracy: {acc:.2f}%")
        return losses, accuracies

    ########################################
    # TRAINING LOOP
    ########################################
    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()
        model.train()

        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = nn.CrossEntropyLoss()(outputs, labels)

            ########################################
            # EWC REGULARIZATION
            ########################################
            if old_models is not None and fishers is not None:
                for old_model, fisher in zip(old_models, fishers):
                    loss += ewc_penalty(model, old_model, fisher, ewc_lambda=ewc_lambda)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        losses.append(avg_loss)

        ########################################
        # EVALUATE ON ALL SEEN TASKS
        ########################################
        print(f"\nEPOCH {epoch+1}/{epochs}")
        print(f"Training Loss: {avg_loss:.4f}")
        print("--- EVALUATION ON TEST TASKS ---")

        task_acc = []
        for task_id, loader in enumerate(test_loaders):
            acc = evaluate(model, loader, device)
            task_acc.append(acc)
            print(f"Task {task_id} Test Accuracy: {acc:.2f}%")

        accuracies.append(task_acc)

        ########################################
        # SAVE CHECKPOINT
        ########################################
        epoch_time = time.time() - epoch_start
        total_time += epoch_time

        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "losses": losses,
            "accuracies": accuracies,
            "total_time": total_time,
            "task_name": task_name
        }, checkpoint_path)

    ########################################
    # FINAL RESULTS
    ########################################
    print(f"\nFinished task '{task_name}'.")
    print(f"Final Training Loss: {losses[-1]:.4f}")
    print("Final Test Accuracy on Evaluated Tasks:")

    for task_id, acc in enumerate(accuracies[-1]):
        print(f"Task {task_id} Test Accuracy: {acc:.2f}%")

    print(f"Total Training Time for task '{task_name}': {total_time:.2f} seconds")

    return losses, accuracies