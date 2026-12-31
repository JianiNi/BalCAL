import lightning.pytorch as pl
from torch import nn, optim
import torch
from torchmetrics.classification import Accuracy
from src.utils.metrics import Calibration


class BalCAL_models(pl.LightningModule):
    def __init__(self, model, num_classes, delta=1.0, loss='CE'):
        super().__init__()
        self.delta = delta
        self.model = model
        self.num_classes = num_classes
        assert isinstance(num_classes, int), "num_classes must be an integer"
        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.valid_acc = Accuracy(task="multiclass", num_classes=num_classes)
        self.cal1 = Calibration(num_classes,n_bins = 15)
        self.cal2 = Calibration(num_classes,n_bins = 15)
        if loss != 'CE':
            raise ValueError("Only CE is included")
        self.criterion = nn.CrossEntropyLoss()
        self.save_hyperparameters(ignore=["model"])

    def loss_etf_logits(self, features, labels):
        if self.model.batch_scaling:
            cur_M = self.produce_Ew(labels, self.num_classes) * self.model.ori_M
            return self.model.beta * torch.matmul(features, cur_M)
        return self.model.etf_logits(features)

    def training_step(self, batch, batch_idx):
        x, y = batch
        
        y_linear, feat_ETF, y_preds = self.model(x,return_all = True)
        y_ETF = self.loss_etf_logits(feat_ETF, y)
        
        train_acc = self.train_acc(y_preds, y)

        self.cal1.update(y_linear.detach(), y, from_logits=True)
        self.cal2.update(self.model.etf_logits(feat_ETF.detach()), y, from_logits=True)
        
        loss1 = self.criterion(y_linear, y)
        loss2 = self.criterion(y_ETF, y)
        
        self.log("loss1", loss1, on_step=True, on_epoch=False)
        self.log("loss2", loss2, on_step=True, on_epoch=False)
        
        loss = self.model.lamd * loss1 + (1-self.model.lamd)* loss2
       
        self.log("train_accuracy", train_acc, on_step=True, on_epoch=False)
        self.log("train_loss", loss, on_step=True, on_epoch=False)

        return loss
        
    def validation_step(self, batch, batch_idx):
        x, y = batch

        y_linear, feat_ETF, y_preds = self.model(x,return_all = True)
        y_ETF = self.loss_etf_logits(feat_ETF, y)

        loss1 = self.criterion(y_linear, y)
        loss2 = self.criterion(y_ETF, y)
      
        loss = loss1 + loss2
        val_acc= self.valid_acc(y_preds, y)
        conf, acc = self.cal1.handel(y_preds.detach().softmax(1), y)
        avg_conf = conf.mean()
        ece, mce, _= self.cal1.calibrate(conf,acc)
        self.valid_cal.update(y_preds.detach(), y, from_logits=True)
        self.log("valid_accuracy", val_acc, on_step=True, on_epoch=False)
        self.log("valid_loss", loss, on_step=True, on_epoch=False)
        self.log("valid_loss_epoch", loss, on_step=False, on_epoch=True, sync_dist=True)
        self.log("valid_conf", avg_conf, on_step=True, on_epoch=False)
        self.log("valid_conf_epoch", avg_conf, on_step=False, on_epoch=True)
        self.log("valid_ece", ece, on_step=True, on_epoch=False)

        self.log("valid_mce", mce, on_step=True, on_epoch=False)


    def on_train_epoch_start(self):
        self.cal1.reset()
        self.cal2.reset()

    def on_train_epoch_end(self):
        print("====================="+str(self.current_epoch)+"=====================")
        with torch.no_grad():
            self.model.lamd.fill_(self.find_lamd(delta=self.delta, tol=1e-4))
        self.log('train_acc_epoch', self.train_acc)

    def on_validation_epoch_start(self):
        self.valid_cal = Calibration(self.num_classes, n_bins=15)

    def on_validation_epoch_end(self):
        _, _, ece, mce, _ = self.valid_cal.compute()
        self.log("valid_ece_epoch", ece)
        self.log("valid_mce_epoch", mce)
        self.log('valid_acc_epoch', self.valid_acc)
        

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=1e-4)
        return optimizer

    
    def produce_Ew(self, label, num_classes):
        uni_label, count = torch.unique(label, return_counts=True)
        batch_size = label.size(0)
        uni_label_num = uni_label.size(0)
        assert batch_size == torch.sum(count)
        gamma = batch_size / uni_label_num
        Ew = torch.ones(1, num_classes, device=label.device)
        for i in range(uni_label_num):
            label_id = uni_label[i]
            label_count = count[i]
            length = torch.sqrt(gamma / label_count)
            Ew[0, label_id] = length
        return Ew
    
    def find_lamd(self, delta=0.9, tol=1e-3):
        if not 0 < tol < 1:
            raise ValueError("Expected 0 < tol < 1")
        _, _, a, targets = self.cal1.switch()
        _, _, b, _ = self.cal2.switch()
        probability = bool(self.model.probability_fusion)
        if probability:
            a, b = a.softmax(1), b.softmax(1)

        # Evaluate the actual Eq. (7) gap. Accuracy can jump at class changes.
        gaps = {}
        def gap(g):
            if g not in gaps:
                mixed = g * a + (1 - g) * b
                probs = mixed if probability else mixed.softmax(1)
                confidence, prediction = probs.max(1)
                gaps[g] = (confidence.mean() - delta * prediction.eq(targets).float().mean()).item()
            return gaps[g]

        # Keep all candidates from the original binary search.
        left, right = 0.0, 1.0
        gap(right)
        gap(left)
        while right - left > tol:
            mid = (left + right) / 2
            if gap(mid) < 0:
                left = mid
            else:
                right = mid

        # Check a uniform grid, then refine the best sampled neighbourhood.
        # This is a bounded heuristic, not a global optimality guarantee.
        for i in range(1, 16):
            gap(i / 16)
        best = min(gaps, key=lambda g: abs(gaps[g]))
        step = 1 / 16
        while step > tol:
            step /= 2
            gap(max(0.0, best - step))
            gap(min(1.0, best + step))
            best = min(gaps, key=lambda g: abs(gaps[g]))
        return best
