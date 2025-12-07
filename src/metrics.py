import torch

def compute_mean_iou(logits, masks, num_classes=7):
    preds = torch.argmax(logits, dim=1)
    ious = []
    for cls in range(num_classes):
        pred_cls = preds == cls
        mask_cls = masks == cls
        inter = (pred_cls & mask_cls).sum().item()
        union = (pred_cls | mask_cls).sum().item()
        if union == 0:
            continue
        ious.append(inter / union)
    return sum(ious)/len(ious) if ious else 0.0
