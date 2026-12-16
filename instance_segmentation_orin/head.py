import torch.nn as nn
import torch
import math
from blocks import Conv, DFLDecoder, Proto
from neck import Neck
from utils import make_anchors, dist2bbox


class Detect(nn.Module):
    def __init__(self, num_classes=3, channels=(128, 256, 512), reg_max=16):
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.stride = torch.tensor([8.0, 16.0, 32.0])
        # self.register_buffer(
        #     "stride", torch.tensor([8.0, 16.0, 32.0], dtype=torch.float32)
        # )

        c_reg = max(16, channels[0] // 4, reg_max * 4)  # 64
        c_cls = max(channels[0], min([num_classes, 100]))  # 128

        self.reg_branch = nn.ModuleList(
            nn.Sequential(
                Conv(ch, c_reg, kernel_size=3),
                Conv(c_reg, c_reg, kernel_size=3),
                nn.Conv2d(c_reg, 4 * reg_max, kernel_size=1),
            )
            for ch in channels
        )  # (B,64,40,40), (B,64,20,20), (B,64,10,10)

        self.cls_branch = nn.ModuleList(
            nn.Sequential(
                Conv(ch, c_cls, kernel_size=3),
                Conv(c_cls, c_cls, kernel_size=3),
                nn.Conv2d(c_cls, num_classes, kernel_size=1),
            )
            for ch in channels
        )  # (B,3,40,40), (B,3,20,20), (B,10,10,10)

        self.anchors = None
        self.shape = None
        self.number_output = num_classes + 4 * reg_max
        self.dfl_decoder = DFLDecoder(reg_max)

    def bias_init(self):
        for reg, cls, s in zip(self.reg_branch, self.cls_branch, self.stride):
            reg[-1].bias.data[: 4 * self.reg_max] = 1.0
            cls[-1].bias.data[: self.num_classes] = math.log(
                5 / self.num_classes / (320 / s) ** 2
            )

    def forward(self, feats):
        """
        p3_out (B,128,40,40)
        p4_out (B,256,20,20)
        p5_out (B,512,10,10)
        """
        x = []
        """
        [(B,67,40,40),(B,67,20,20),(B,67,10,10)]
        """

        for i, f in enumerate(feats):
            x.append(torch.cat([self.reg_branch[i](f), self.cls_branch[i](f)], dim=1))

        if self.training:
            return x

        # ---- 추론: 하나로 합쳐 디코딩 ----

        B = x[0].shape[0]

        shape = [
            f.shape[-2:] for f in feats
        ]  # [Size([40,40]), Size([20,20]), Size([10,10])]

        if self.shape != shape:
            self.anchors, self.strides = make_anchors(feats, self.stride)
            self.anchors = self.anchors.transpose(0, 1)  # (2,2100)
            self.strides = self.strides.transpose(0, 1)  # (1,2100)
            self.shape = shape

        # (B, 67, 2100)
        x_cat = torch.cat([idx_x.view(B, self.number_output, -1) for idx_x in x], dim=2)
        box, cls = x_cat.split((4 * self.reg_max, self.num_classes), dim=1)

        dist = self.dfl_decoder(box)  # (B,4,2100)
        dbox = dist2bbox(dist, self.anchors.unsqueeze(0), dim=1) * self.strides

        return torch.cat([dbox, cls.sigmoid()], dim=1)  # (32,14,2100)

class Segment(Detect):
    def __init__(self, num_classes=3, channels=(128, 256, 512), reg_max=16, num_masks=32, proto_hidden=128):
        super().__init__(num_classes, channels, reg_max)
        self.num_masks = num_masks
        self.proto = Proto(channels[0], proto_hidden, num_masks)

        c_mask = max(channels[0] // 4, num_masks)
        self.mask_branch = nn.ModuleList(
            nn.Sequential(
                Conv(ch, c_mask, kernel_size=3),
                Conv(c_mask, c_mask, kernel_size=3),
                nn.Conv2d(c_mask, num_masks, kernel_size=1),
            ) for ch in channels
        )

    def forward(self, feats):
        B = feats[0].shape[0]

        proto = self.proto(feats[0])

        mask_coefficients = torch.cat([self.mask_branch[i](f).view(B, self.num_masks, -1) for i, f in enumerate(feats)], dim=2)

        x = super().forward(feats)

        if self.training:
            return x, mask_coefficients, proto

        return torch.cat([x,mask_coefficients], dim=1), proto

if __name__ == "__main__":
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.xpu.is_available():
        device = "xpu"
    else:
        device = "cpu"

    print(device)

    p3 = torch.randn(1, 128, 40, 40).to(device)
    p4 = torch.randn(1, 256, 20, 20).to(device)
    p5 = torch.randn(1, 512, 10, 10).to(device)
    feats = [p3, p4, p5]

    head = Detect(num_classes=3, channels=(128, 256, 512)).to(device)
    head.bias_init()
    head.train()

    outs = head(feats)
    print("[train] 반환 개수:", len(outs))
    print("[train] shapes  :", [o.shape for o in outs])

    head.eval()
    with torch.no_grad():
        y = head(feats)
    print("[eval] out:", y.shape)

    boxes, scores = y[:, :4], y[:, 4:]
    print("box 범위 :", boxes.min().item(), boxes.max().item())
    print("score 범위:", scores.min().item(), scores.max().item())
    print("유효 박스:", bool((boxes[:, 0] <= boxes[:, 2]).all()))

    head = Segment(num_classes=3, channels=(128, 256, 512)).to(device)
    head.bias_init()

    head.train()
    x, mc, proto = head(feats)
    print("[train] x    :", [o.shape for o in x])  # [(1,67,40,40), (1,67,20,20), (1,67,10,10)]
    print("[train] mc   :", mc.shape)              # (1,32,2100)
    print("[train] proto:", proto.shape)           # (1,32,80,80)

    head.eval()
    with torch.no_grad():
        y, proto = head(feats)
    print("[eval] y    :", y.shape)                # (1,39,2100)
    print("[eval] proto:", proto.shape)            # (1,32,80,80)