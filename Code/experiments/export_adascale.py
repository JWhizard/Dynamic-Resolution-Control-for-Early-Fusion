"""Export a detector with its AdaScale regressor in one graph, then build TensorRT.

The regressor reads the detector's own last backbone feature map inside the
same engine, as in AdaScale, so its cost is charged to every inference. The
detection path is the validated export unchanged; outputs are 'detections'
and 'scale' (the Eq. 3 regression value). Build flags match the gated engines.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import torch
from experiments.adascale import ScaleRegressor, Tap


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class YoloGraph(torch.nn.Module):
    def __init__(self, model, head):
        super().__init__(); self.model, self.head = model, head; self.tap = Tap('yolo', model)

    def forward(self, images):
        detections = self.model(images)
        if isinstance(detections, (list, tuple)):
            detections = detections[0]
        return detections, self.head(self.tap.value)


class TorchvisionGraph(torch.nn.Module):
    def __init__(self, model, family, head):
        super().__init__(); self.model, self.family, self.head = model, family, head

    def forward(self, images, image_size):
        from torchvision.models.detection.image_list import ImageList
        sizes = [(image_size[0], image_size[1])]
        batch = ImageList(images, sizes)
        body = self.model.backbone.body(images)
        scale = self.head(list(body.values())[-1])
        features = self.model.backbone.fpn(body)
        if self.family == 'fasterrcnn':
            proposals, _ = self.model.rpn(batch, features)
            detections, _ = self.model.roi_heads(features, proposals, sizes)
        else:
            features = list(features.values())
            outputs = self.model.head(features)
            anchors = self.model.anchor_generator(batch, features)
            counts = [f.shape[-2] * f.shape[-1] * 9 for f in features]
            split = {k: list(v.split(counts, dim=1)) for k, v in outputs.items()}
            anchor_split = [list(a.split(counts)) for a in anchors]
            detections = self.model.postprocess_detections(split, anchor_split, sizes)
        d = detections[0]
        keep = (d['labels'] > 0) & (d['scores'] > .001)
        result = torch.cat([d['boxes'][keep], d['scores'][keep, None], (d['labels'][keep, None] - 1).float()], dim=1)
        return torch.cat([result, result.new_zeros((300, 6))], dim=0)[:300].reshape(300, 6), scale


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--family', required=True, choices=['yolo', 'fasterrcnn', 'retinanet'])
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--regressor', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    saved = torch.load(a.regressor, map_location='cpu', weights_only=True)
    if saved['family'] != a.family:
        raise ValueError('regressor family mismatch')
    head = ScaleRegressor(saved['channels']); head.load_state_dict(saved['state']); head.eval()
    path = a.output / 'full.onnx'
    if a.family == 'yolo':
        from fusion.preprocess import load_model
        model = load_model(str(a.weights), 'cpu')
        det = model.model[-1]; det.export = True; det.dynamic = True; det.format = 'onnx'
        graph = YoloGraph(model, head).eval()
        args, names, axes = (torch.zeros(1, 4, 352, 576),), ['images'], {'images': {2: 'height', 3: 'width'}}
        shapes = ('1x4x256x320', '1x4x352x576', '1x4x640x640'); workspace = 512
        nms_patch = None
    else:
        from experiments.detector_families import Detector
        from experiments.export_family_full import export_batched_nms
        model = Detector(a.weights, 'cpu').model
        graph = TorchvisionGraph(model, a.family, head).eval()
        args = (torch.zeros(1, 4, 384, 576), torch.tensor([360, 576], dtype=torch.int64))
        names, axes = ['images', 'image_size'], {'images': {2: 'height', 3: 'width'}}
        shapes = ('1x4x256x320', '1x4x384x576', '1x4x640x640'); workspace = 1024
        nms_patch = export_batched_nms
    from torchvision.ops import boxes as box_ops
    original = box_ops.batched_nms
    try:
        if nms_patch:
            box_ops.batched_nms = nms_patch
        with torch.inference_mode():
            torch.onnx.export(graph, args, str(path), input_names=names, output_names=['detections', 'scale'],
                              opset_version=17, dynamo=False, dynamic_axes=axes)
    finally:
        box_ops.batched_nms = original
    import onnx
    graph_fix = None
    if a.family == 'fasterrcnn':
        # Same fix as fix_roi_onnx.py for the validated engine: explicit
        # seven-class bbox-coder dimensions for zero-element ROI reshapes.
        import numpy as np
        from onnx import numpy_helper
        model_proto = onnx.load(str(path)); nodes = {n.name: n for n in model_proto.graph.node}
        for name, value in [('/roi_heads/Constant_2', 28), ('/roi_heads/Constant_37', 7)]:
            attr = next(x for x in nodes[name].attribute if x.name == 'value')
            if numpy_helper.to_array(attr.t).tolist() != [-1]:
                raise ValueError('unexpected exported graph')
            attr.t.CopyFrom(numpy_helper.from_array(np.array([value], np.int64)))
        onnx.save(model_proto, str(path))
        graph_fix = 'fix_roi_onnx.py constants: [N,-1]->[N,28], [N,-1,4]->[N,7,4]'
    onnx.checker.check_model(onnx.load(str(path)))
    engine = a.output / 'model.engine'
    command = ['/usr/src/tensorrt/bin/trtexec', '--onnx=' + str(path), '--saveEngine=' + str(engine),
               '--minShapes=images:' + shapes[0], '--optShapes=images:' + shapes[1], '--maxShapes=images:' + shapes[2],
               f'--memPoolSize=workspace:{workspace}', '--builderOptimizationLevel=2', '--noTF32', '--skipInference']
    started = time.monotonic()
    with (a.output / 'build.log').open('x') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('TensorRT build failed; see ' + str(a.output / 'build.log'))
    record = dict(family=a.family, engine='model.engine', onnx='full.onnx', checkpoint=str(a.weights.resolve()),
                  checkpoint_sha256=sha(a.weights), regressor=str(a.regressor.resolve()), regressor_sha256=sha(a.regressor),
                  regressor_epoch=saved['epoch'], onnx_sha256=sha(path), engine_sha256=sha(engine),
                  export_source_sha256=sha(__file__), precision='fp32_no_tf32', input_channel_order='B,G,R,IR',
                  outputs=['detections', 'scale'], graph_fix=graph_fix, build_command=command, build_seconds=time.monotonic() - started,
                  method='AdaScale re-implementation: regressor on the detector\'s last backbone feature map inside the same engine')
    (a.output / 'engine.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
