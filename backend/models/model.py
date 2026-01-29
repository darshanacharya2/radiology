import torch.nn as nn
from torchvision import models

def build_model(num_classes):
    model = models.densenet121(pretrained=False)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model
