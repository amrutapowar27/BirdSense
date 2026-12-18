
import torch
import torch.nn as nn


# ==============================================
# BASIC RESIDUAL BLOCK
# ==============================================

class BasicBlock(nn.Module):

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Identity()

        if stride != 1 or in_channels != out_channels:

            self.shortcut = nn.Sequential(

                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),

                nn.BatchNorm2d(out_channels)

            )

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity

        out = self.relu(out)

        return out


# ==============================================
# RESNET-18 ARCHITECTURE
# ==============================================

class ResNet18(nn.Module):

    def __init__(self, num_classes=22, dropout=0.3):

        super().__init__()

        self.in_channels = 64

        # Initial convolution
        self.conv1 = nn.Conv2d(
            2,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(64)

        self.relu = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )

        # ResNet-18 residual layers
        # Block configuration: [2, 2, 2, 2]

        self.layer1 = self._make_layer(
            64,
            2,
            stride=1
        )

        self.layer2 = self._make_layer(
            128,
            2,
            stride=2
        )

        self.layer3 = self._make_layer(
            256,
            2,
            stride=2
        )

        self.layer4 = self._make_layer(
            512,
            2,
            stride=2
        )

        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Dropout
        self.dropout = nn.Dropout(p=dropout)

        # Classification head
        self.fc = nn.Linear(
            512,
            num_classes
        )

        self._initialize_weights()


    # ==========================================
    # MAKE RESIDUAL LAYER
    # ==========================================

    def _make_layer(self, out_channels, blocks, stride):

        layers = []

        # First residual block
        layers.append(
            BasicBlock(
                self.in_channels,
                out_channels,
                stride
            )
        )

        self.in_channels = out_channels

        # Remaining residual blocks
        for _ in range(1, blocks):

            layers.append(
                BasicBlock(
                    self.in_channels,
                    out_channels
                )
            )

        return nn.Sequential(*layers)


    # ==========================================
    # WEIGHT INITIALIZATION
    # ==========================================

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

            elif isinstance(module, nn.BatchNorm2d):

                nn.init.constant_(module.weight, 1)

                nn.init.constant_(module.bias, 0)

            elif isinstance(module, nn.Linear):

                nn.init.normal_(
                    module.weight,
                    0,
                    0.01
                )

                nn.init.constant_(
                    module.bias,
                    0
                )


    # ==========================================
    # FORWARD PASS
    # ==========================================

    def forward(self, x):

        # Initial convolution
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.maxpool(x)

        # Residual layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Global average pooling
        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        # Dropout
        x = self.dropout(x)

        # Classification
        x = self.fc(x)

        return x


# ==============================================
# MODEL CREATION FUNCTION
# ==============================================

def create_resnet18(num_classes=22, dropout=0.3):

    return ResNet18(
        num_classes=num_classes,
        dropout=dropout
    )


# ==============================================
# ARCHITECTURE TEST
# ==============================================

if __name__ == "__main__":

    print("\n==============================================")
    print(" RESNET-18 ARCHITECTURE TEST")
    print("==============================================")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model = create_resnet18(
        num_classes=22,
        dropout=0.3
    ).to(device)

    model.eval()

    # Test input
    test_input = torch.randn(
        2,
        2,
        128,
        501,
        device=device
    )

    with torch.no_grad():

        output = model(test_input)

    # Parameter count
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\n--- MODEL INFORMATION ---")

    print("Input shape:", tuple(test_input.shape))

    print("Output shape:", tuple(output.shape))

    print(
        "Total parameters:",
        f"{total_parameters:,}"
    )

    print(
        "Trainable parameters:",
        f"{trainable_parameters:,}"
    )

    print("Number of classes:", output.shape[1])

    print(
        "Output finite:",
        torch.isfinite(output).all().item()
    )

    print("\n--- RESIDUAL BLOCK CONFIGURATION ---")

    print("Layer 1:", len(model.layer1), "blocks")

    print("Layer 2:", len(model.layer2), "blocks")

    print("Layer 3:", len(model.layer3), "blocks")

    print("Layer 4:", len(model.layer4), "blocks")

    print("\nRESNET-18 ARCHITECTURE TEST COMPLETED")
