
import torch
import torch.nn as nn

from torchvision.models import (
    resnet34,
    ResNet34_Weights
)


def create_transfer_resnet34(
    num_classes=22,
    dropout=0.3,
    freeze_backbone=False
):

    # Load ImageNet pretrained ResNet-34
    model = resnet34(
        weights=ResNet34_Weights.IMAGENET1K_V1
    )

    # Save original pretrained first convolution
    pretrained_conv = model.conv1

    # Create a new first convolution for 2 input channels
    new_conv = nn.Conv2d(
        in_channels=2,
        out_channels=64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False
    )

    # Adapt pretrained RGB weights to two channels
    with torch.no_grad():

        adapted_weights = pretrained_conv.weight.mean(
            dim=1,
            keepdim=True
        )

        new_conv.weight.copy_(
            adapted_weights.repeat(1, 2, 1, 1)
        )

    model.conv1 = new_conv

    # Replace original classifier with dropout + 22 classes
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(512, num_classes)
    )

    # Optionally freeze pretrained backbone
    if freeze_backbone:

        for name, parameter in model.named_parameters():

            if not name.startswith("fc."):

                parameter.requires_grad = False

    return model


if __name__ == "__main__":

    print("\n==============================================")
    print(" IMAGENET TRANSFER RESNET-34 TEST")
    print("==============================================")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = create_transfer_resnet34(
        num_classes=22,
        dropout=0.3,
        freeze_backbone=False
    ).to(device)

    model.eval()

    test_input = torch.randn(
        2, 2, 128, 501,
        device=device
    )

    with torch.no_grad():

        output = model(test_input)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Device:", device)
    print("Input shape:", tuple(test_input.shape))
    print("Output shape:", tuple(output.shape))
    print("First convolution:", model.conv1.weight.shape)
    print("Total parameters:", f"{total_parameters:,}")
    print("Trainable parameters:", f"{trainable_parameters:,}")
    print("Output finite:", torch.isfinite(output).all().item())

    print("\nTRANSFER MODEL TEST COMPLETED")
