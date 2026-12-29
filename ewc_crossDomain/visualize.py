import os
import matplotlib.pyplot as plt
import torch


def denormalize_image(img):
    """
    Undo normalization from:
    Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    """
    img = img * 0.5 + 0.5
    return torch.clamp(img, 0, 1)


def visualize_dataset(loader, dataset_name, save_dir, num_images=6):
    images, labels = next(iter(loader))

    plt.figure(figsize=(12, 3))

    for i in range(num_images):
        img = denormalize_image(images[i])
        img = img.permute(1, 2, 0).cpu().numpy()

        plt.subplot(1, num_images, i + 1)
        plt.imshow(img)
        plt.title(f"{dataset_name}\n{labels[i].item()}")
        plt.axis("off")

    plt.suptitle(f"{dataset_name} Sample Images")

    save_path_png = os.path.join(save_dir, f"{dataset_name}.png")
    save_path_pdf = os.path.join(save_dir, f"{dataset_name}.pdf")

    plt.savefig(save_path_png, dpi=300, bbox_inches="tight")
    plt.savefig(save_path_pdf, bbox_inches="tight")

    print(f"Saved visualization: {save_path_png}")

    plt.close()


def visualize_all_datasets(tasks, get_dataset, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    for task in tasks:
        print(f"\nVisualizing dataset: {task}")
        train_loader, _ = get_dataset(task)
        visualize_dataset(train_loader, task, save_dir)