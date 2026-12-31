import torch
from collections import OrderedDict
from src.models.WRN import WideResNet_BalCAL


def load_model(name, dataset, path, device="cuda:0"):
    if name == "BalCAL":
        if dataset.find("CIFAR100") != -1:
            model = WideResNet_BalCAL(num_classes=100, depth=28, width=10, num_input_channels=3)
        elif dataset.find("CIFAR10") != -1 or dataset.find("SVHN") != -1:
            model = WideResNet_BalCAL(num_classes=10, depth=28, width=10, num_input_channels=3)
        else:
            raise ValueError(f"Unknown dataset: {dataset}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        checkpoint_cleaned = OrderedDict()
        for key in checkpoint['state_dict'].keys():
            if not key.startswith("model."):
                continue
            new_key = key.removeprefix("model.")
            checkpoint_cleaned[new_key] = checkpoint['state_dict'][key]
        checkpoint_cleaned = {k: v for k, v in checkpoint_cleaned.items() if k != ""}
        model.load_state_dict(checkpoint_cleaned, strict=True)
        return model.to(device)
    raise ValueError(f"Expected a BalCAL checkpoint, got {name}")
