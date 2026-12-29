import os
import torch
import torch.optim as optim
from copy import deepcopy

from datasets_loader import get_dataset
from model import CNN
from train import train_task, evaluate
from ewc import compute_fisher
from visualize import visualize_all_datasets

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

########################################
# EXPERIMENT DIRECTORIES
########################################

BASE_DIR = os.getcwd()

CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints_cross_domain_ewc")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
DATASET_PLOT_DIR = os.path.join(PLOTS_DIR, "dataset_samples")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(DATASET_PLOT_DIR, exist_ok=True)

########################################
# CROSS-DOMAIN TASK ORDER
########################################

tasks = ["mnist", "fashion", "cifar10", "svhn"]

########################################
# VISUALIZE DATASETS
########################################

print("\nVisualizing all datasets and saving sample images...\n")
visualize_all_datasets(tasks, get_dataset, DATASET_PLOT_DIR)

########################################
# MODEL + OPTIMIZER
########################################

model = CNN().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

########################################
# CONTINUAL LEARNING STORAGE
########################################

old_models = []
fishers = []
test_loaders = []

########################################
# TRAIN TASKS SEQUENTIALLY
########################################

for task_id, task in enumerate(tasks):
    print("\n==============================")
    print(f"Training on: {task}")
    print("==============================")

    train_loader, test_loader = get_dataset(task)
    test_loaders.append(test_loader)

    task_checkpoint_dir = os.path.join(CHECKPOINT_DIR, task)

    losses, accuracies = train_task(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        device=device,
        task_name=task,
        test_loaders=test_loaders,
        checkpoint_dir=task_checkpoint_dir,
        old_models=old_models if task_id > 0 else None,
        fishers=fishers if task_id > 0 else None
    )

    print(f"\nComputing Fisher information for task: {task}")
    fisher = compute_fisher(model, train_loader, device)

    old_model = deepcopy(model.state_dict())
    fishers.append(fisher)
    old_models.append(old_model)

    print(f"\nEvaluation after training task: {task}")

    for i, loader in enumerate(test_loaders):
        acc = evaluate(model, loader, device)
        print(f"Task {i} accuracy: {acc:.2f}%")

print("\n==============================")
print("Training completed for all tasks.")
print("==============================")