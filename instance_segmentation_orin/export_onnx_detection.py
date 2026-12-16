import torch
import torch.nn as nn
import torch.nn.functional as F
from model import InstanceSegmentation

class Transform(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model=model

    def forward(self, x):
        x=x.float().unsqueeze(0).permute(0,3,1,2)   # (H,W,3) uint8 BGR -> (1,3,H,W) float
        x=x[:,[2,1,0],:,:]                          # BGR -> RGB (학습은 RGB)
        x=F.interpolate(x,size=(320,320),mode="bilinear",align_corners=False)  # 학습 데이터처럼 안티에일리어싱 없이
        x=x/255.0
        out=self.model(x)                           # output (1,4+2+32,2100), proto (1,32,80,80)
        return out

model=InstanceSegmentation(num_classes=2)
load_weight=torch.load(r"./ckpt/best_weights.pth", map_location="cpu")
model.load_state_dict(load_weight["model_state_dict"])

deploy=Transform(model).eval()

dummy = torch.zeros(480, 848, 3, dtype=torch.uint8)  # D405 원본 크기 (다른 크기도 가능)

# head가 anchor를 처음 forward 때 만들어 저장함 -> 변환 전에 한 번 돌려 둠
with torch.no_grad():
    deploy(dummy)

torch.onnx.export(
    deploy,
    dummy,
    r"./onnx/instance_segmentation.onnx",
    input_names=["image"],
    output_names=["output", "proto"],
    opset_version=17,
    dynamo=False,
    external_data=False,
    dynamic_axes={"image": {0: "height", 1: "width"}},
)
print("저장완료")
