"""ResNet-18 baseline and ResNet architecture builder for DermaMNIST."""

from copy import deepcopy
from functools import partial

import torch
from torch import nn

from src.search_space import DEFAULT_ACTIVATION, validate_architecture


BASELINE_ARCHITECTURE = {
    "stage_blocks": [2, 2, 2, 2],
    "stage_channels": [64, 128, 256, 512],
    "kernel_sizes": [3, 3, 3, 3],
    "dropout": 0.0,
}


ACTIVATION_LAYERS = {
    "relu": partial(nn.ReLU, inplace=True),
    "leaky_relu": partial(nn.LeakyReLU, negative_slope=0.01, inplace=True),
    "silu": partial(nn.SiLU, inplace=True),
    "gelu": nn.GELU,
}


class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int,
                 activation: str = DEFAULT_ACTIVATION) -> None:
        super().__init__()
        padding = kernel_size // 2
        activation_layer = ACTIVATION_LAYERS[activation]
        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            activation_layer(),
            nn.Conv2d(out_channels, out_channels, kernel_size, 1, padding, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )
        self.activation = activation_layer()

    def forward(self, inputs):
        return self.activation(self.residual(inputs) + self.shortcut(inputs))


class ArchitectureResNet(nn.Module):
    def __init__(self, architecture: dict) -> None:
        super().__init__()
        validate_architecture(architecture)
        self.architecture = deepcopy(architecture)
        first_channels = architecture["stage_channels"][0]
        activation = architecture.get("activation", DEFAULT_ACTIVATION)
        self.stem = nn.Sequential(
            nn.Conv2d(3, first_channels, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(first_channels),
            nn.ReLU(inplace=True),
        )
        stages = []
        in_channels = first_channels
        for index, (block_count, out_channels, kernel_size) in enumerate(
            zip(
                architecture["stage_blocks"],
                architecture["stage_channels"],
                architecture["kernel_sizes"],
            )
        ):
            blocks = [BasicBlock(in_channels, out_channels, kernel_size, 1 if index == 0 else 2, activation)]
            blocks.extend(
                BasicBlock(out_channels, out_channels, kernel_size, 1, activation)
                for _ in range(block_count - 1)
            )
            stages.append(nn.Sequential(*blocks))
            in_channels = out_channels
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(architecture["dropout"])
        self.classifier = nn.Linear(in_channels, 7)

    def forward(self, images):
        features = self.stages(self.stem(images))
        features = self.pool(features).flatten(1)
        return self.classifier(self.dropout(features))


class BaselineResNet(ArchitectureResNet):
    def __init__(self) -> None:
        super().__init__(deepcopy(BASELINE_ARCHITECTURE))


def build_model(architecture: dict) -> ArchitectureResNet:
    return ArchitectureResNet(architecture)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def count_macs(model: nn.Module, input_shape=(1, 3, 64, 64)) -> int:
    """Count Conv2d and Linear multiply-accumulates, excluding bias and other ops."""
    total = 0

    def count(layer, inputs, output):
        nonlocal total
        if isinstance(layer, nn.Conv2d):
            height, width = layer.kernel_size
            products = (layer.in_channels // layer.groups) * height * width
        else:
            products = layer.in_features
        total += output.numel() * products

    modes = [(layer, layer.training) for layer in model.modules()]
    handles = []
    parameter = next(model.parameters())
    try:
        model.eval()
        for layer, _ in modes:
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                handles.append(layer.register_forward_hook(count))
        with torch.inference_mode():
            model(parameter.new_zeros(input_shape))
    finally:
        for handle in handles:
            handle.remove()
        for layer, was_training in modes:
            layer.training = was_training
    return total


def architecture_cost(architecture: dict) -> tuple[int, int]:
    """Return trainable parameters and MACs per image using shapes alone."""
    with torch.device("meta"):
        model = build_model(architecture)
    return count_parameters(model), count_macs(model)
