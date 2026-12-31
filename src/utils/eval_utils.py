import torchvision.transforms as transforms
import os
from torchvision.datasets import CIFAR10, SVHN, CIFAR100
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassCalibrationError, Accuracy
import torch.nn.functional as F
import torch
from src.utils.metrics import AdaptiveECELoss, ClasswiseECELoss, brier, nll


def eval_test_data(model, dataset, batch_size, device):
    test_dataset, num_classes, _, _ = get_dataset(dataset)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size)
    accuracy = Accuracy(task="multiclass", num_classes=num_classes)
    accuracy = accuracy.to(device)
    ece = MulticlassCalibrationError(num_classes=num_classes, n_bins=15, norm='l1')
    mce = MulticlassCalibrationError(num_classes=num_classes, n_bins=15, norm='max')
    aece = AdaptiveECELoss(n_bins=15).to(device)
    cece = ClasswiseECELoss(n_bins=15).to(device)
    ece = ece.to(device)
    mce = mce.to(device)
    y_preds = []
    y_targets = []
    with torch.no_grad():
        for j, (images, labels) in enumerate(test_dataloader):
            images = images.to(device)
            labels = labels.to(device)
            preds = model(images)
            probs = F.softmax(preds, dim=1)
            acc = accuracy(probs, labels)
            ece.update(probs, labels)
            mce.update(probs, labels)
            y_targets.append(labels)
            y_preds.append(probs)
    y_preds = torch.cat(y_preds, dim=0)
    y_targets = torch.cat(y_targets, dim=0)

    ece_calc = ece.compute()
    mce_calc = mce.compute()
    acc = accuracy.compute()
    conf = y_preds.max(1).values.mean()
    aece_calc = aece(y_preds, y_targets) 
    cece_calc = cece(y_preds, y_targets) 
    nll_value = nll(y_preds, y_targets) 
    brier_score = brier(y_preds, y_targets)
    return ece_calc, mce_calc, aece_calc, cece_calc, acc, conf, nll_value, brier_score


def get_dataset(dataset, train=False):
    if dataset == "SVHN":
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465),  (0.2023, 0.1994, 0.2010))])
        if train==True:
            dataset = SVHN(os.getcwd()+"/data/", download=True, transform=transform, split="train")
        else:
            dataset = SVHN(os.getcwd()+"/data/", download=True, transform=transform, split="test")
        num_classes = 10
        n_samples = 10000
        input_shape = [1, 32, 32]
    elif dataset == "CIFAR10":
        dataset = CIFAR10(os.getcwd()+"/data/", download=True, transform=transforms.Compose([transforms.ToTensor(),  transforms.Normalize((0.4914, 0.4822, 0.4465),  (0.247, 0.243, 0.261))]), train=train)
        input_shape=[1, 32, 32]
        n_samples=10000
        num_classes=10
    elif dataset == "CIFAR100":
        dataset = CIFAR100(os.getcwd()+"/data/", download=True, transform=transforms.Compose([transforms.ToTensor(),  transforms.Normalize((0.5074,0.4867,0.4411),(0.2011,0.1987,0.2025))]), train=train)
        input_shape=[1, 32, 32]
        n_samples=10000
        num_classes=100
    return dataset, num_classes, n_samples, input_shape
