import torch
import torch.nn as nn
from torchvision import models

class SegmentationModel(nn.Module):
    def __init__(self, NUM_CLASSES=10):
        super(SegmentationModel, self).__init__()
        # Load a pre-trained DeepLabV3 model
        self.model = models.segmentation.deeplabv3_mobilenet_v3_large(pretrained=True)
        # Adjust the classifier head if the number of classes differs
        self.model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=(1, 1))

    def forward(self, x):
        # DeepLabV3 returns a dictionary; we usually want the 'out' key
        return self.model(x)['out']