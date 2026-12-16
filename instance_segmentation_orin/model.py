import torch
import torch.nn as nn
from backbone import cnn
from neck import Neck
from head import Segment

class InstanceSegmentation(nn.Module):
    def __init__(self, num_classes=2, channels=(128, 256, 512), n=1, reg_max=16):
        super().__init__()
        self.backbone = cnn()
        self.neck = Neck(channels=channels, n=n)
        self.head = Segment(num_classes=num_classes, channels=channels, reg_max=reg_max)
        self.head.bias_init()

    def forward(self, x):
        c3, c4, c5 = self.backbone(x)
        p3, p4, p5 = self.neck(c3, c4, c5)
        return self.head([p3, p4, p5])

    def load_backbone(self, path, device="cpu"):
        load_weight = torch.load(path, map_location=device)
        # pretrained_cnn_gb10의 pretrained_cnn_*.pth = 분류 모델 전체(stem, stage1~5, classifier)
        # DDP로 저장했어도 model.module.state_dict()라서 "module." 접두사는 없음 (혹시 있으면 뗌)
        load_weight = {k[len("module."):] if k.startswith("module.") else k: v for k, v in load_weight.items()}
        # 분류 head(classifier.*)는 세그멘테이션에 필요 없으니 버림 -> 나머지는 strict로 전부 맞아야 함
        state = {k: v for k, v in load_weight.items() if not k.startswith("classifier.")}
        missing, unexpected = self.backbone.load_state_dict(state, strict=True)
        return missing, unexpected

    def load_detection(self, path, device="cpu"):
        state = torch.load(path, map_location=device)["model_state_dict"]
        own = self.state_dict()
        state = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
        missing, unexpected = self.load_state_dict(state, strict=False)
        return missing, unexpected

if __name__=="__main__":
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.xpu.is_available():
        device = "xpu"
    else:
        device = "cpu"

    # model = InstanceSegmentation(num_classes=3).to(device)

    # missing, unexpected = model.load_backbone(r"./state_dict/pretrained_cnn_19.pth", device)

    # print("missing  :", missing)
    # print("unexpected:", unexpected)

    # x = torch.randn(1,3,320,320).to(device)

    # model.train()
    # out = model(x)
    # print("[train] shape:", [o.shape for o in out])

    # # model.eval()
    # # with torch.no_grad():
    # #     y = model(x)
    # # print("[eval] out:", y.shape)

    # total_parameter = sum(p.numel() for p in model.parameters())
    # print(f"파라미터: {total_parameter/1000000:.2f}M")

    # trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # print(f"학습대상: {trainable/1000000:.2f}M")

    # model.train()
    # loss = sum(o.sum() for o in model(x))
    # loss.backward()
    # first = model.backbone.stem[0].weight.grad
    # print("백본까지 gradient 도달:", first is not None and first.abs().sum().item() > 0)
    # print("백본까지 gradient 도달:", loss)

    model = InstanceSegmentation(num_classes=2).to(device)

    # GB10에서 ImageNet-1K로 학습한 분류 가중치에서 백본만 불러옴
    missing, unexpected = model.load_backbone(r"./state_dict/pretrained_cnn_19.pth", device)
    print("missing  :", missing)      # 비어 있어야 정상
    print("unexpected:", unexpected)  # 비어 있어야 정상

    x = torch.randn(1, 3, 320, 320).to(device)

    model.train()
    out, mc, proto = model(x)
    print("[train] x    :", [o.shape for o in out])
    print("[train] mc   :", mc.shape)      # (1,32,2100)
    print("[train] proto:", proto.shape)   # (1,32,80,80)

    model.eval()
    with torch.no_grad():
        y, proto = model(x)
    print("[eval] y:", y.shape)            # (1,38,2100) = 4+2+32

    # gradient 확인: 기존 sum(o.sum() for o in model(x))는 튜플 때문에 에러
    model.train()
    out, mc, proto = model(x)
    loss = sum(o.sum() for o in out) + mc.sum() + proto.sum()
    loss.backward()
    print("proto까지 gradient:", model.head.proto.conv1.conv.weight.grad is not None)
    print("백본까지 gradient :", model.backbone.stem[0].weight.grad is not None)
