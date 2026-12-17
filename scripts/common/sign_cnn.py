"""Stage-2 classifier: hand-built CNN, 48x48 RGB crop -> one of 43 sign classes.

Architecture from context.md section 9 (the "own CNN" requirement):

    48x48x3
      -> Block1: Conv3x3  32 -> BN -> ReLU -> Conv3x3  32 -> BN -> ReLU -> MaxPool  (48->24)
      -> Block2: Conv3x3  64 -> BN -> ReLU -> Conv3x3  64 -> BN -> ReLU -> MaxPool  (24->12)
      -> Block3: Conv3x3 128 -> BN -> ReLU -> Conv3x3 128 -> BN -> ReLU -> MaxPool  (12->6)
      -> Block4: Conv3x3 256 -> BN -> ReLU -> Conv3x3 256 -> BN -> ReLU -> MaxPool  (6->3)
      -> Global Average Pooling -> Dropout 0.4 -> FC 256 -> ReLU -> FC 43 (logits)

VGG-style, trained from scratch (no pretrained weights). Convs use bias=False
since BatchNorm follows each of them. Lives in common/ so the trainer, the
evaluator and the inference module all build the identical network.
"""

from __future__ import annotations

import torch.nn as nn

NUM_CLASSES = 43
IMG_SIZE = 48
INPUT_CHANNELS = 3


def _block(c_in: int, c_out: int) -> nn.Sequential:
    """Two 3x3 convs (BN+ReLU each) followed by 2x2 max pool."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SignCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            _block(INPUT_CHANNELS, 32),
            _block(32, 64),
            _block(64, 128),
            _block(128, 256),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)          # global average pooling
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = x.flatten(1)                            # (N, 256)
        return self.classifier(x)                   # logits, no softmax


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def eval_transform():
    """Inference-time transform -- MUST match the non-training branch of the
    trainer (ToTensor + normalisation to [-1, 1]), no augmentation."""
    from torchvision import transforms
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])


def load_sign_cnn(weights: str, device="cpu") -> SignCNN:
    """Build SignCNN and load a checkpoint written by train_gtsrb_cnn.py
    (a dict with a 'model' key) or a raw state_dict."""
    import torch
    model = SignCNN()
    ckpt = torch.load(weights, map_location=device, weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device).eval()
    return model


if __name__ == "__main__":
    import torch

    m = SignCNN()
    print(f"trainable params: {count_parameters(m):,}")
    out = m(torch.zeros(2, 3, IMG_SIZE, IMG_SIZE))
    print(f"forward OK: input (2,3,48,48) -> output {tuple(out.shape)}")
