import torch.nn as nn
from torchvision import models
from config import NUM_CLASSES, DEVICE


def build_alexnet(freeze_backbone: bool):
    model = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    
    in_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(in_features, NUM_CLASSES)

    return model.to(DEVICE)