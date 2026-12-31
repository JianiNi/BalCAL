from copy import copy
import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from torchvision.datasets import CIFAR10, SVHN, CIFAR100
import torch
import os
from src.lightning_modules.One_Stage import BalCAL_models
from src.models.WRN import WideResNet_BalCAL
import torch.utils.data as data
from argparse import ArgumentParser
from torch.utils.data import DataLoader
from lightning.pytorch import Trainer, seed_everything
import torchvision.transforms as transforms
from lightning.pytorch.callbacks import ModelCheckpoint
import time

def main():
    parser = ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds_per_job", type=int, default=1)
    parser.add_argument("--dataset", choices=["CIFAR10","CIFAR100","SVHN"], default="CIFAR10")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=18)
    parser.add_argument("--model", choices=["BalCAL"], default="BalCAL")
    parser.add_argument("--loss", choices=["CE"], default="CE")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lamd", type=float, default=0.5, help="Initial gamma; use 0.8 for the earlier public setting")
    parser.add_argument("--fusion", choices=["probability", "logits"], default="probability")
    parser.add_argument("--batch-scaling", action="store_true", help="Scale ETF loss weights by batch class counts")
    parser.add_argument("--beta", type=float, default=1.0, help="Fixed ETF scale (default: 1)")
    parser.add_argument("--delta", type=float, default=1.0)
    if torch.cuda.is_available():
        parser.add_argument("--accelerator", type=str, default="gpu")
    else:
        parser.add_argument("--accelerator", type=str, default="cpu")
    parser.add_argument("--wandb", action="store_true", help="Enable optional Weights & Biases logging")
    args = parser.parse_args()
    if args.devices < 1 or args.num_workers < 0:
        parser.error("Require positive devices and nonnegative num_workers")
    if not 0 <= args.lamd <= 1 or min(args.batch_size, args.epochs, args.seeds_per_job) < 1:
        parser.error("Require 0 <= lamd <= 1 and positive batch size, epochs and seeds_per_job")

    if args.dataset == "CIFAR10":
        transform = transforms.Compose([transforms.ToTensor(), transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.Normalize((0.4914, 0.4822, 0.4465),  (0.247, 0.243, 0.261))])
        train_dataset = CIFAR10(os.getcwd()+"/data/", download=True, transform=transform, train=True)
        num_classes = 10 
    elif args.dataset == "CIFAR100":
        transform = transforms.Compose([transforms.ToTensor(), transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.Normalize((0.5074,0.4867,0.4411),(0.2011,0.1987,0.2025))])
        train_dataset = CIFAR100(os.getcwd()+"/data/", download=True, transform=transform, train=True)
        num_classes = 100
    elif args.dataset == "SVHN":
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465),  (0.2023, 0.1994, 0.2010))])
        train_dataset = SVHN(os.getcwd()+"/data/", download=True, transform=transform, split="train")
        num_classes = 10 
    else:
        raise Exception("Oops, requested dataset does not exist!")

    if args.dataset == "CIFAR100":
        #The validation propertion is actually 1-valid_proportion
        valid_proportion = 0.95
    else:
        valid_proportion = 0.85

    train_set_size = int(len(train_dataset) * valid_proportion)
    valid_set_size = len(train_dataset) - train_set_size


    torch_seed = torch.Generator()
    torch_seed.manual_seed(1)
    train_set, valid_set = data.random_split(train_dataset, [train_set_size, valid_set_size], generator=torch_seed)
    # Preserve the split without changing the training dataset's transform.
    valid_set.dataset = copy(train_dataset)
    valid_set.dataset.transform = transforms.Compose([transform.transforms[0], transform.transforms[-1]])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, num_workers=args.num_workers)
    valid_loader = DataLoader(valid_set, batch_size=args.batch_size, num_workers=args.num_workers)

    for i in range(args.seeds_per_job):
        seed = args.seed + i

        model_name = args.dataset+"_"+args.model+"_"+str(args.delta)+"_"+str(args.loss)+"_seed"+str(seed)
        model_name += "_" + args.fusion + ("_scaled" if args.batch_scaling else "")
        torch_seed.manual_seed(seed)
        seed_everything(seed, workers=True)

        save_dir = "./experiment_results/"+ args.dataset+"_" + args.model+"/"+time.strftime('%y%m%d%H%M%S')
    
        os.makedirs(save_dir, exist_ok=True)
    
        checkpoint_callback = ModelCheckpoint(dirpath=save_dir+"/checkpoints/", every_n_epochs=1, save_top_k=1, mode="min", monitor='valid_loss_epoch', auto_insert_metric_name=False, filename=model_name+'-epoch={epoch:02d}')
        wandb_logger = False
        if args.wandb:
            from lightning.pytorch.loggers import WandbLogger
            wandb_logger = WandbLogger(project='ETF_WRN', save_dir=save_dir, name=model_name)
            wandb_logger.experiment.config.update(vars(args))
        trainer = Trainer(logger=wandb_logger, max_epochs=args.epochs, callbacks=[checkpoint_callback], accelerator=args.accelerator, devices=args.devices, enable_progress_bar=False)

        model = WideResNet_BalCAL(num_classes=num_classes, depth=28, width=10, num_input_channels=3, lamd=args.lamd, beta=args.beta,
                                  fusion=args.fusion, batch_scaling=args.batch_scaling)
        lightning_module = BalCAL_models(model, num_classes, delta=args.delta, loss=args.loss)

        print("===================================")
        print('save_dir:'+save_dir)
        print("===================================")

        trainer.fit(model=lightning_module, train_dataloaders=train_loader, val_dataloaders=valid_loader)
        print("Best checkpoint:", checkpoint_callback.best_model_path)
        if args.wandb:
            import wandb
            wandb.finish()


if __name__ == "__main__":
    main()
