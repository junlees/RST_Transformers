import torch
import torch.nn.functional as F


def accuracy(output, target):
    with torch.no_grad():
        pred = torch.argmax(output, dim=1)
        assert pred.shape[0] == len(target)
        correct = 0
        correct += torch.sum(pred == target).item()
    return correct / len(target)


def top_k_acc(output, target, k=3):
    with torch.no_grad():
        pred = torch.topk(output, k, dim=1)[1]
        assert pred.shape[0] == len(target)
        correct = 0
        for i in range(k):
            correct += torch.sum(pred[:, i] == target).item()
    return correct / len(target)


def mse(output, target):
    with torch.no_grad():
        return F.mse_loss(output, target).item()


def mae(output, target):
    with torch.no_grad():
        return F.l1_loss(output, target).item()


def rmse(output, target):
    with torch.no_grad():
        return torch.sqrt(F.mse_loss(output, target)).item()
    
def cross_entropy(output, target):
    with torch.no_grad():
        return F.cross_entropy(output, target).item()


