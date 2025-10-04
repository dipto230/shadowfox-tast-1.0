# src/model.py
import torch
import torch.nn as nn
import timm

class ImageClassifier(nn.Module):
    def __init__(self, num_classes=4, model_name='resnet34', pretrained=True):
        super().__init__()
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.model(x)
