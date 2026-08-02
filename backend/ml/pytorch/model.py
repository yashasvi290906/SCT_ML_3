from __future__ import annotations

import types

import torch
import torch.nn as nn
import torchvision.models as models

from ml.pytorch.config import config


def build_model(model_name: str | None = None) -> nn.Module:
    if model_name is None:
        model_name = config.model_name

    weights = _pretrained_weights(model_name) if config.pretrained else None

    if model_name == "efficientnet_b0":
        backbone = models.efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features

    elif model_name == "efficientnet_b3":
        backbone = models.efficientnet_b3(weights=weights)
        in_features = backbone.classifier[1].in_features

    elif model_name == "resnet50":
        backbone = models.resnet50(weights=weights)
        in_features = backbone.fc.in_features
        _normalize_resnet(backbone)

    elif model_name == "convnext_tiny":
        backbone = models.convnext_tiny(weights=weights)
        in_features = _last_linear_in_features(backbone.classifier)
        backbone.classifier = nn.Sequential(
            nn.Flatten(1),
            _build_classifier(in_features),
        )
        return backbone

    else:
        raise ValueError(
            f"Unsupported model architecture: '{model_name}'. "
            f"Choose from: efficientnet_b0, efficientnet_b3, resnet50, convnext_tiny"
        )

    backbone.classifier = _build_classifier(in_features)
    return backbone


def _build_classifier(in_features: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Dropout(p=config.dropout1),
        nn.Linear(in_features, config.hidden_dim),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(config.hidden_dim),
        nn.Dropout(p=config.dropout2),
        nn.Linear(config.hidden_dim, config.num_classes),
    )


def _last_linear_in_features(module: nn.Module) -> int:
    for child in reversed(list(module.modules())):
        if isinstance(child, nn.Linear):
            return child.in_features
    raise ValueError("No Linear layer found in classifier")


def _pretrained_weights(model_name: str):
    registry = {
        "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        "efficientnet_b3": models.EfficientNet_B3_Weights.IMAGENET1K_V1,
        "resnet50": models.ResNet50_Weights.IMAGENET1K_V1,
        "convnext_tiny": models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
    }
    if model_name not in registry:
        raise ValueError(f"Unknown model: {model_name}")
    return registry[model_name]


def _normalize_resnet(backbone: models.ResNet) -> None:
    """Restructure ResNet to expose .features and .classifier.

    Removes stem + layer blocks from the root module and reparents them
    under a ``features`` Sequential, then overrides ``forward`` to route
    through ``features → avgpool → flatten → classifier``.

    After this call the model behaves identically to EfficientNet /
    ConvNeXt for ``freeze_backbone`` and ``unfreeze_top_layers``.
    """
    conv1 = backbone.conv1; bn1 = backbone.bn1
    relu = backbone.relu; maxpool = backbone.maxpool
    layer1 = backbone.layer1; layer2 = backbone.layer2
    layer3 = backbone.layer3; layer4 = backbone.layer4

    for name in ("conv1", "bn1", "relu", "maxpool",
                 "layer1", "layer2", "layer3", "layer4"):
        delattr(backbone, name)

    backbone.features = nn.Sequential(
        conv1, bn1, relu, maxpool,
        layer1, layer2, layer3, layer4,
    )

    def _forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    backbone.forward = types.MethodType(_forward, backbone)


def freeze_backbone(model: nn.Module) -> None:
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_top_layers(model: nn.Module, unfreeze_ratio: float = 0.25) -> None:
    blocks = list(model.features)
    n_to_unfreeze = max(1, int(len(blocks) * unfreeze_ratio))
    for block in blocks[-n_to_unfreeze:]:
        for param in block.parameters():
            param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True
