import torch
import torch.nn as nn
import torch.nn.functional as F

class GlassesClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=2, padding=1), # [B, 32 ,56, 56]
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1), # [B, 64 ,28, 28]
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1), # [B, 128, 14, 14]
            nn.BatchNorm2d(num_features=128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        feat = self.features(x) # [B, 128, 1, 1]
        feat = feat.view(x.size(0), -1)
        logits = self.fc(feat) # [B, num_classes]
        return logits
