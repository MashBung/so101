import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU()

        # 마지막 BN의 가중치를 0으로 시작 (zero-init residual)
        # -> 처음에는 out = 0 이라 블록이 shortcut만 통과시키는 것처럼 동작
        # -> 블록을 많이 쌓아도 초반 학습이 안정적
        nn.init.zeros_(self.bn2.weight)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(identity + out)


class cnn(nn.Module):
    # stage1~5 블록 수: 1, 3, 4, 6, 3 (ResNet-34식, 36층)
    # pretrained_cnn_gb10(ImageNet-1K 분류)과 같은 구조 -> 그 가중치를 그대로 불러올 수 있음
    # 세그멘테이션용이라 classifier는 없음 (불러올 때 classifier.* 키는 model.load_backbone에서 버림)
    def __init__(self):
        super().__init__()

        # 320 -> 160
        # (B,32,160,160)
        self.stem = nn.Sequential(
            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )

        # 160 (해상도가 높아서 느린 구간 -> 블록 1개)
        # (B,32,160,160)
        self.stage1 = nn.Sequential(
            ResidualBlock(32, 32, stride=1),
        )

        # 160 -> 80 (블록 3개)
        # (B,64,80,80)
        self.stage2 = nn.Sequential(
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64, stride=1),
            ResidualBlock(64, 64, stride=1),
        )

        # 80 -> 40 (블록 4개)
        # (B,128,40,40)
        self.stage3 = nn.Sequential(
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128, stride=1),
            ResidualBlock(128, 128, stride=1),
            ResidualBlock(128, 128, stride=1),
        )

        # 40 -> 20 (블록 6개, 가장 많이 넣는 곳 = ResNet의 conv4_x)
        # (B,256,20,20)
        self.stage4 = nn.Sequential(
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256, stride=1),
            ResidualBlock(256, 256, stride=1),
            ResidualBlock(256, 256, stride=1),
            ResidualBlock(256, 256, stride=1),
            ResidualBlock(256, 256, stride=1),
        )

        # 20 -> 10 (블록 3개)
        # (B,512,10,10)
        self.stage5 = nn.Sequential(
            ResidualBlock(256, 512, stride=2),
            ResidualBlock(512, 512, stride=1),
            ResidualBlock(512, 512, stride=1),
        )

    def forward(self, x):
        x = self.stage2(self.stage1(self.stem(x)))  # (B,64,80,80)
        c3 = self.stage3(x)   # (B,128,40,40) -> P3
        c4 = self.stage4(c3)  # (B,256,20,20) -> P4
        c5 = self.stage5(c4)  # (B,512,10,10) -> P5
        return c3, c4, c5


if __name__ == "__main__":
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.xpu.is_available():
        device = "xpu"
    else:
        device = "cpu"
    print(device)

    backbone = cnn().to(device)

    # 분류 가중치에서 classifier.* 만 빼고 불러오기
    load_weight = torch.load(r"./state_dict/pretrained_cnn_19.pth", map_location=device)
    load_weight = {k: v for k, v in load_weight.items() if not k.startswith("classifier.")}
    backbone.load_state_dict(load_weight, strict=True)
    backbone.eval()

    n_params = sum(p.numel() for p in backbone.parameters())
    print(f"params: {n_params / 1e6:.1f}M")

    x = torch.randn(1, 3, 320, 320).to(device)

    with torch.no_grad():
        c3, c4, c5 = backbone(x)

    print("C3:", c3.shape)  # [1, 128, 40, 40]
    print("C4:", c4.shape)  # [1, 256, 20, 20]
    print("C5:", c5.shape)  # [1, 512, 10, 10]
