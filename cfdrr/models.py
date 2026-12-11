"""ResNet-50 real/fake detector shared by every method."""

import torch
import torch.nn as nn
import torchvision


class ResNet50Detector(nn.Module):
    """ResNet-50 with a 2-way head (logit 0 = Real, logit 1 = Fake).

    `features(x)` returns the 2048-d pooled backbone embedding phi(x);
    `forward(x)` returns the logits of the original detector head.
    The state-dict keys (`resnet.*`) match the checkpoints released with the paper.
    """

    feature_dim = 2048

    def __init__(self, imagenet_init=False):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if imagenet_init else None
        self.resnet = torchvision.models.resnet50(weights=weights)
        self.resnet.fc = nn.Linear(self.feature_dim, 2)

    def features(self, x):
        r = self.resnet
        x = r.maxpool(r.relu(r.bn1(r.conv1(x))))
        x = r.layer4(r.layer3(r.layer2(r.layer1(x))))
        return torch.flatten(r.avgpool(x), 1)

    def forward(self, x):
        return self.resnet.fc(self.features(x))


def load_detector(checkpoint=None):
    """Detector from a checkpoint ({'state_dict': ...} or a bare state dict).

    Without a checkpoint the backbone starts from ImageNet weights (used by
    pretrain.py to train the initial detector).
    """
    if checkpoint is None:
        return ResNet50Detector(imagenet_init=True)
    model = ResNet50Detector(imagenet_init=False)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = state.get('state_dict', state)
    model.load_state_dict(state)
    print(f"[model] loaded {checkpoint}")
    return model
