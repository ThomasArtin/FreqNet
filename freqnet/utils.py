import torch
import torch.nn as nn


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_macs(model, *inputs):
    total = 0

    def add_macs(module, _, output):
        nonlocal total
        if isinstance(module, nn.Conv2d):
            total += (
                module.in_channels // module.groups
                * module.out_channels
                * module.kernel_size[0]
                * module.kernel_size[1]
                * output.shape[-2]
                * output.shape[-1]
            )
        elif isinstance(module, nn.Linear):
            total += module.in_features * module.out_features

    handles = [
        module.register_forward_hook(add_macs)
        for module in model.modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    ]

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            model(*inputs)
    finally:
        model.train(was_training)
        for handle in handles:
            handle.remove()

    return total


def summarize(model, *inputs):
    return {"parameters": count_parameters(model), "macs": count_macs(model, *inputs)}
