import torch
import torch.nn as nn

def compute_fisher(model, dataloader, device):
    """
    Compute diagonal Fisher Information Matrix for the current task.
    Returns a dictionary with one importance tensor per parameter.
    """

    fisher = {}

    for name, param in model.named_parameters():
        fisher[name] = torch.zeros_like(param, device=device)

    model.eval()

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        model.zero_grad()

        outputs = model(images)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        loss.backward()

        for name, param in model.named_parameters():
            if param.grad is not None:
                fisher[name] += param.grad.detach() ** 2

    for name in fisher:
        fisher[name] /= len(dataloader)

    return fisher


def ewc_penalty(model, old_model, fisher, ewc_lambda=50.0):
    """
    Compute EWC regularization penalty:
    lambda * sum( fisher * (theta - theta_old)^2 )
    """

    loss = torch.tensor(0.0, device=next(model.parameters()).device)

    for name, param in model.named_parameters():
        old_param = old_model[name].to(param.device)
        fisher_param = fisher[name].to(param.device)

        loss += (fisher_param * (param - old_param) ** 2).sum()

    return ewc_lambda * loss