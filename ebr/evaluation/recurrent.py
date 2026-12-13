"""Decode and evaluate the recurrent RVT and SMamba detectors."""
import json

import torch
from torchvision.ops import batched_nms

from ebr.evaluation.detection import evaluate


def postprocess(prediction: torch.Tensor, cfg: dict) -> list:
    """Convert YOLOX center boxes to image corners before class-wise NMS."""
    p = prediction[0].detach().float()
    if not torch.isfinite(p).all():
        raise RuntimeError('Nonfinite decoded predictions')
    score, category = (p[:, 4:5] * p[:, 5:]).max(1)
    box = torch.cat((p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2), 1)
    box[:, [0, 2]] = box[:, [0, 2]].clamp(0, 640)
    box[:, [1, 3]] = box[:, [1, 3]].clamp(0, 360)
    valid = (box[:, 2] > box[:, 0]) & (box[:, 3] > box[:, 1])
    keep = (score >= cfg['score_floor']) & valid & torch.isfinite(box).all(1)
    box, score, category = box[keep], score[keep], category[keep]
    indices = batched_nms(box, score, category, cfg['nms_iou'])[:cfg['max_detections']]
    return torch.cat((box[indices], score[indices, None], category[indices, None]), dim=1).cpu().tolist()


def validate(model, datasets, mode: str, cfg: dict, limit: int) -> tuple[list, dict]:
    """Carry state only across consecutive windows in the same recording."""
    model.eval()
    records = []
    with torch.inference_mode():
        for ds in datasets:
            states = None
            for index in range(len(ds)):
                if limit and index >= limit:
                    break
                sample = ds[index]
                if mode == 'single_window' or sample['meta']['reset_before']:
                    states = None
                x = torch.from_numpy(sample['input']).unsqueeze(0).cuda()
                pred, _, states = model(x, states=states)
                labels = zip(sample['gt_xyxy'].tolist(), sample['classes'])
                record = dict(sequence=ds.sequence_id, meta=sample['meta'],
                              pred=postprocess(pred, cfg),
                              gt=[[*box, int(cls)] for box, cls in labels],
                              ignore=sample['ignore_xyxy'].tolist())
                records.append(record)
            frames = min(limit, len(ds)) if limit else len(ds)
            print(json.dumps(dict(event='validation_sequence', mode=mode,
                                  sequence=ds.sequence_id, frames=frames)), flush=True)
    metrics = evaluate(records)
    metrics['per_sequence'] = {
        ds.sequence_id: evaluate([r for r in records if r['sequence'] == ds.sequence_id])
        for ds in datasets
    }
    return records, metrics
