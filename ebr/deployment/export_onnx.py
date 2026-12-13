"""Export a frame detector to ONNX with reference inputs and outputs."""
from __future__ import annotations

import argparse
from bisect import bisect_left
import json
from pathlib import Path
import sys

from ebr.utils.paths import run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=16)
    args = parser.parse_args()
    if args.samples < 1:
        raise RuntimeError('Provide a positive sample count')
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.upstream))
    import numpy as np
    import onnx
    import torch
    from ebr.data.dataset import load_sequences
    from ebr.models.evrtdetr import EvRTDETRAdapter
    from tools.train_evrtdetr import load_detector, postprocess

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, 'mha'):
        torch.backends.mha.set_fastpath_enabled(False)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for export/reference inference')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = EvRTDETRAdapter().cuda().eval()
    load_detector(model, checkpoint['ema_detector'])

    class FrameDetector(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = model.backbone
            self.encoder = model.encoder
            self.decoder = model.decoder

        def forward(self, events: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.decoder(self.encoder(self.backbone(events)))
            return out['pred_logits'], out['pred_boxes']

    network = FrameDetector().eval()
    datasets = load_sequences(args.data, args.split, 'train')
    ds = datasets[0]
    # Space reference windows evenly across the recording.
    indices = np.linspace(0, len(ds) - 1, args.samples, dtype=int).tolist()
    inputs, logits, boxes, metadata, sensors, native = [], [], [], [], [], []
    with torch.no_grad():
        for index in indices:
            sample = ds[index]
            x = torch.from_numpy(sample['input'][None]).cuda()
            pred_logits, pred_boxes = network(x)
            inputs.append(sample['input'])
            logits.append(pred_logits.cpu().numpy()[0])
            boxes.append(pred_boxes.cpu().numpy()[0])
            native.append(np.asarray(postprocess(
                model, {'pred_logits': pred_logits, 'pred_boxes': pred_boxes},
                {'score_floor': .001, 'max_detections': 100}), dtype=np.float32))
            metadata.append(sample['meta'])
            events = ds._array()
            lo = bisect_left(events[:, 3], sample['meta']['begin_us'])
            hi = bisect_left(events[:, 3], sample['meta']['cutoff_us'])
            sensors.append(np.array(events[lo:hi, :4]))
        example = torch.from_numpy(inputs[0][None]).cuda()
        torch.onnx.export(network, example, str(args.output / 'detector.onnx'),
                          input_names=['events'], output_names=['logits', 'boxes'],
                          opset_version=17, do_constant_folding=True)
    onnx.checker.check_model(str(args.output / 'detector.onnx'))
    arrays = dict(inputs=np.stack(inputs), logits=np.stack(logits), boxes=np.stack(boxes))
    arrays.update({f'events_{i}': a for i, a in enumerate(sensors)})
    arrays.update({f'native_{i}': a for i, a in enumerate(native)})
    np.savez_compressed(args.output / 'fixtures.npz', **arrays)
    np.asarray(inputs[0][None], dtype=np.float32).tofile(args.output / 'input.bin')
    manifest = dict(checkpoint=str(args.checkpoint), checkpoint_epoch=checkpoint.get('epoch'),
                    seed=checkpoint.get('seed'), stage='frame', torch=torch.__version__,
                    onnx=onnx.__version__, job_id=run_id(),
                    input_shape=[1, 10, 384, 640], opset=17,
                    samples=metadata, source=str(ds.event_path),
                    outputs='raw logits and normalized cxcywh; postprocessing on CPU',
                    command=sys.argv)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(status='exported', output=str(args.output))), flush=True)


if __name__ == '__main__':
    main()
