import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import make_anchors, dist2bbox, bbox_iou, crop_mask
from tal import TaskAlignedAssigner

class DetectionLoss(nn.Module):
    def __init__(self, num_classes, reg_max=16, strides=(8, 16, 32)):
        super().__init__()
        self.num_classes = num_classes
        self.number_output = num_classes + 4 * reg_max
        self.reg_max = reg_max
        self.strides = strides
        self.assigner = TaskAlignedAssigner(topk=10, num_classes=num_classes)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, preds, gt_labels, gt_bboxes, mask_gt, gt_masks):
        """
        preds: [(b, 67, 40, 40), (b, 67, 20, 20), (b, 67, 10, 10)]
        gt_labels: (b, max_gt, 1)
        gt_bboxes: (b, max_gt, 4)
        mask_gt: (b, max_gt, 1)
        """

        preds, mc, proto = preds  # Segment head 반환값 (x, mc, proto)

        device = preds[0].device
        B = preds[0].shape[0]

        pred_cat = torch.cat([p.view(B, self.number_output, -1) for p in preds], dim=2)
        # (b,74,2100)
        pred_dist, pred_scores = pred_cat.split(
            (4 * self.reg_max, self.num_classes), dim=1
        )
        """
        pred_dist: (32,64,2100)
        pred_scores: (32,10,2100)
        """

        pred_dist = pred_dist.permute(0, 2, 1).contiguous()  # (B,2100,64)
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()  # (B,2100,3)

        anc_points, stride_tensor = make_anchors(preds, self.strides)
        """
        (2100,2), (2100,1)
        """

        anc_points_px = anc_points * stride_tensor  # 격자 -> 픽셀 (2100,2)

        pred_bboxes = self.decode_boxes(
            pred_dist, anc_points, stride_tensor
        )  # (32,2100,4)

        # --- 라벨 할당 ---
        target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),  # (32,2100,10)
            pred_bboxes.detach(),  # (32,2100,4)
            anc_points_px,  # (2100,2)
            gt_labels,  # (32, max_gt, 1)
            gt_bboxes,  # (32, max_gt, 4)
            mask_gt,  # (32, max_gt, 1)
        )
        """
        target_bboxes  (32, 2100, 4)     float    박스 좌표
        target_scores  (32, 2100, 3)    float    soft label [0, 1]
        fg_mask        (32, 2100)        bool     positive 여부
        """

        # --- cls 손실 (BCE) ---
        target_scores_sum = max(target_scores.sum(), 1)
        loss_cls = self.bce(pred_scores, target_scores).sum() / target_scores_sum

        # --- box 손실 (CIoU) ---
        loss_box = torch.tensor(0.0, device=device)
        loss_dfl = torch.tensor(0.0, device=device)
        loss_seg = torch.tensor(0.0, device=device)
        if fg_mask.any():  # fg_mask (B,2100) bool, N = positive 앵커 수
            pred_pos = pred_bboxes[fg_mask]  # (B,2100,4) -> (N,4)
            target_pos = target_bboxes[fg_mask]  # (B,2100,4) -> (N,4)
            weight = target_scores.sum(-1)[fg_mask]  # (B,2100,3) -> (32,2100) -> (N,)

            iou = bbox_iou(pred_pos, target_pos, xywh=False, CIoU=True).squeeze(-1)
            # bbox_iou -> (N,1), squeeze(-1) -> (N,)
            loss_box = ((1.0 - iou) * weight).sum() / target_scores_sum
            # 스칼라
            
            # --- DFL ---
            # 정답 박스 -> 정답 거리(ltrb, 격자 단위)로 역변환
            target_ltrb = self.bboxdist(
                target_bboxes, anc_points_px, stride_tensor
            )  #  (32, 2100, 4)
            pred_dist_pos = pred_dist[fg_mask].view(-1, 4, self.reg_max)  # (N, 4, 16)
            target_ltrb_pos = target_ltrb[fg_mask]  # (N, 4)
            loss_dfl = (
                self.df_loss(pred_dist_pos, target_ltrb_pos).squeeze(-1) * weight
            ).sum() / target_scores_sum

            # --- mask 손실 ---
            loss_seg = self.mask_loss(fg_mask, target_gt_idx, target_bboxes, gt_masks, mc, proto)

        return loss_cls, loss_box, loss_dfl, loss_seg

    def df_loss(self, pred_dist, target_dist):
        # pred_dist:   (N, 4, 16)  positive의 분포 로짓
        # target_dist: (N, 4)           정답 거리 (격자 단위, 0~reg_max-1)
        tl = target_dist.long()  # (N, 4)
        tr = tl + 1  # (N,4)
        wl = tr - target_dist  # 왼쪽 가중 (4 - 3.7 = 0.3)
        wr = target_dist - tl  # 오른쪽 가중 (3.7 - 3 = 0.7)

        loss = (
            F.cross_entropy(
                pred_dist.view(-1, self.reg_max), tl.view(-1), reduction="none"
            ).view(tl.shape)
            * wl  # (N, 4)
            + F.cross_entropy(
                pred_dist.view(-1, self.reg_max), tr.view(-1), reduction="none"
            ).view(tr.shape)
            * wr  # (N, 4)
        )
        return loss.mean(-1, keepdim=True)  # 4개 변 평균 -> (N, 1)

    def decode_boxes(self, pred_dist, anc_points, stride_tensor):
        # pred_dist: (B, 2100, 64) 분포 로짓 -> 픽셀 xyxy (B, 2100, 4)
        B, A, _ = pred_dist.shape
        proj = torch.arange(self.reg_max, dtype=pred_dist.dtype, device=pred_dist.device)
        dist = pred_dist.view(B, A, 4, self.reg_max).softmax(-1) @ proj  # (B, 2100, 4) 격자 단위 ltrb
        return dist2bbox(dist, anc_points, dim=-1) * stride_tensor

    def bboxdist(self, bboxes, anc_points, stride_tensor):
        # 픽셀 박스 -> 격자 단위 거리 ltrb
        anc = anc_points / stride_tensor  # (2100,2)
        boxes = bboxes / stride_tensor  #  (32, 2100, 4)
        x1y1, x2y2 = boxes.chunk(2, dim=-1)
        lt = anc - x1y1
        rb = x2y2 - anc
        dist = torch.cat([lt, rb], dim=-1)
        return dist.clamp_(0, self.reg_max - 1 - 0.01)

    def mask_loss(self, fg_mask, target_gt_idx, target_bboxes, gt_masks, mc, proto):
        """
        fg_mask:       (B, 2100)          bool
        target_gt_idx: (B, 2100)          앵커별 담당 GT 번호
        target_bboxes: (B, 2100, 4)       픽셀 xyxy (320 기준)
        gt_masks:      (B, max_gt, 80, 80)
        mc:            (B, 32, 2100)
        proto:         (B, 32, 80, 80)
        """
        B, nm, mh, mw = proto.shape
        img_size = mh * 4                                   # 320
        mc = mc.permute(0, 2, 1)                            # (B, 2100, 32)

        loss = 0.0
        for b in range(B):
            fg = fg_mask[b]
            if not fg.any():
                continue

            # 1. positive 앵커가 담당하는 GT 마스크
            gt_idx = target_gt_idx[b][fg]                   # (N,)
            gt_m = gt_masks[b][gt_idx]                      # (N, 80, 80)

            # 2. 마스크 조립: 계수 @ 밑그림 (sigmoid는 BCEWithLogits가 처리)
            pred_m = (mc[b][fg] @ proto[b].view(nm, -1)).view(-1, mh, mw)  # (N, 80, 80)

            # 3. 박스를 마스크 좌표계로 (320 -> 80)
            boxes = target_bboxes[b][fg] / img_size        # (N, 4) 0~1
            mxyxy = boxes * torch.tensor([mw, mh, mw, mh], device=boxes.device)
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])  # (N,) 0~1 정규화 면적

            # 4. 픽셀별 BCE → 박스 밖 0 → 박스 면적으로 정규화
            l = F.binary_cross_entropy_with_logits(pred_m, gt_m, reduction="none")
            loss = loss + (crop_mask(l, mxyxy).mean(dim=(1, 2)) / area.clamp(min=1e-6)).sum()

        return loss / fg_mask.sum().clamp(min=1)