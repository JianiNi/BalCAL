from sklearn import metrics
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
#Metrics from https://github.com/runame/laplace-refinement/blob/main/utils/metrics.py
from torchmetrics.utilities.data import dim_zero_cat

def nll(y_pred, y_true):
    """
    Mean Categorical negative log-likelihood. `y_pred` is a probability vector.
    """
    try:
        y_pred, y_true = y_pred.detach().cpu().numpy(), y_true.cpu().numpy()
    finally:
        return metrics.log_loss(y_true, y_pred, labels=np.arange(y_pred.shape[1]))

def brier(y_pred, y_true):
    try:
        y_pred, y_true = y_pred.detach().cpu().numpy(), y_true.cpu().numpy()
    finally:
        def one_hot(targets, nb_classes):
            res = np.eye(nb_classes)[np.array(targets).reshape(-1)]
            return res.reshape(list(targets.shape)+[nb_classes])

        return metrics.mean_squared_error(y_pred, one_hot(y_true, y_pred.shape[-1]))

def _epoch_cat(values):
    local = dim_zero_cat(values)
    # Lightning's distributed sampler pads each rank to the same length.
    dist = torch.distributed
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        parts = [torch.empty_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, local.contiguous())
        return torch.cat(parts)
    return local


class Calibration(object):
    def __init__(self,num_classes: int, n_bins: int = 15):
        super(Calibration, self).__init__()
        self.num_classes = num_classes
        self.n_bins = n_bins
        self.confidences = []
        self.accuracies = []
        self.targets = []
        self.preds = []

    def reset(self):
        self.confidences = []
        self.accuracies = []
        self.targets = []
        self.preds = []

    def update(self, pred, target, *, from_logits=False):
        # Preserve raw scores for gamma search, even if all scores lie in [0, 1].
        probs = pred.softmax(1) if from_logits else pred
        confidences, accuracies = self.handel(probs, target)
        self.confidences.append(confidences.float())
        self.accuracies.append(accuracies.float())
        self.targets.append(target)
        self.preds.append(pred)

    def compute(self):
        confidences = _epoch_cat(self.confidences)
        accuracies = _epoch_cat(self.accuracies)
        ece, mce, m_ce = self.calibrate(confidences,accuracies)
        return confidences.mean(), accuracies.mean(), ece, mce, m_ce
    
    def switch(self):
        confidences = _epoch_cat(self.confidences)
        accuracies = _epoch_cat(self.accuracies)
        targets  = _epoch_cat(self.targets)
        preds  = _epoch_cat(self.preds)
        return confidences, accuracies, preds, targets
    
    def handel(self, preds, target):
        if not torch.all((preds >= 0) * (preds <= 1)):
            preds = preds.softmax(1)
        if len(target.size()) > 1:

            confidences, predictions = preds.max(dim=1)
            target = target.argmax(dim=1)
        else:
            confidences, predictions = preds.max(dim=1)
        accuracies = predictions.eq(target)
        accuracies = accuracies.to(dtype=confidences.dtype)
        return confidences, accuracies

    def calibrate(self,confidences,accuracies):
        if isinstance(self.n_bins, int):
            self.n_bins = torch.linspace(0, 1, self.n_bins + 1, dtype=confidences.dtype, device=confidences.device)
        acc_bin = torch.zeros(len(self.n_bins), device=confidences.device, dtype=confidences.dtype)
        conf_bin = torch.zeros(len(self.n_bins), device=confidences.device, dtype=confidences.dtype)
        count_bin = torch.zeros(len(self.n_bins), device=confidences.device, dtype=confidences.dtype)

        indices = (torch.bucketize(confidences, self.n_bins, right=True) - 1).clamp(0, len(self.n_bins) - 2)
        count_bin.scatter_add_(dim=0, index=indices, src=torch.ones_like(confidences))
        

        conf_bin.scatter_add_(dim=0, index=indices, src=confidences)
        conf_bin = torch.nan_to_num(conf_bin / count_bin)

        acc_bin.scatter_add_(dim=0, index=indices, src=accuracies)
        acc_bin = torch.nan_to_num(acc_bin / count_bin)
        prop_bin = count_bin / count_bin.sum()

        gaps = torch.abs(acc_bin - conf_bin)
        ece = torch.sum(gaps * prop_bin)
        mce = torch.max(gaps)
        m_ce = torch.min(gaps)

        return ece, mce, m_ce


class AdaptiveECELoss(nn.Module):
    '''
    Compute Adaptive ECE
    '''
    def __init__(self, n_bins=15):
        super(AdaptiveECELoss, self).__init__()
        self.nbins = n_bins

    def histedges_equalN(self, x):
        npt = len(x)
        return np.interp(np.linspace(0, npt, self.nbins + 1),
                     np.arange(npt),
                     np.sort(x))
    def forward(self, logits, labels):
        if not torch.all((logits >= 0) * (logits <= 1)):
            logits = F.softmax(logits, dim=1)
        confidences, predictions = torch.max(logits, 1)
        accuracies = predictions.eq(labels)
        n, bin_boundaries = np.histogram(confidences.cpu().detach(), self.histedges_equalN(confidences.cpu().detach()))
        #print(n,confidences,bin_boundaries)
        bin_boundaries[0] = -np.inf  # include the minimum, including ties
        self.bin_lowers = bin_boundaries[:-1]
        self.bin_uppers = bin_boundaries[1:]
        ece = torch.zeros(1, device=logits.device)
        for bin_lower, bin_upper in zip(self.bin_lowers, self.bin_uppers):
            # Calculated |confidence - accuracy| in each bin
            in_bin = confidences.gt(bin_lower.item()) * confidences.le(bin_upper.item())
            prop_in_bin = in_bin.float().mean()
            if prop_in_bin.item() > 0:
                accuracy_in_bin = accuracies[in_bin].float().mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        return ece.squeeze()
    
class ClasswiseECELoss(nn.Module):
    '''
    Compute Classwise ECE
    '''
    def __init__(self, n_bins=15):
        super(ClasswiseECELoss, self).__init__()
        bin_boundaries = torch.linspace(0, 1, n_bins + 1)
        self.bin_lowers = bin_boundaries[:-1]
        self.bin_uppers = bin_boundaries[1:]

    def forward(self, logits, labels):
        num_classes = logits.size(1)
        if not torch.all((logits >= 0) * (logits <= 1)):
            logits = F.softmax(logits, dim=1)
        per_class_sce = None

        for i in range(num_classes):
            class_confidences = logits[:, i]
            class_sce = torch.zeros(1, device=logits.device)
            labels_in_class = labels.eq(i) # one-hot vector of all positions where the label belongs to the class i

            for bin_lower, bin_upper in zip(self.bin_lowers, self.bin_uppers):
                in_bin = class_confidences.gt(bin_lower.item()) * class_confidences.le(bin_upper.item())
                prop_in_bin = in_bin.float().mean()
                if prop_in_bin.item() > 0:
                    accuracy_in_bin = labels_in_class[in_bin].float().mean()
                    avg_confidence_in_bin = class_confidences[in_bin].mean()
                    class_sce += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

            if (i == 0):
                per_class_sce = class_sce
            else:
                per_class_sce = torch.cat((per_class_sce, class_sce), dim=0)

        sce = torch.mean(per_class_sce)
        return sce
