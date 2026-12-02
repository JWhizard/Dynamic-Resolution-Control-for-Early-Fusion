"""TensorRT adapter for detector+AdaScale engines (outputs 'detections', 'scale').

Pre/post-processing is the same code as the validated adapters
(tensorrt_backend for YOLO, family_trt_backend for Torchvision families).
After infer(), last_scale_signal holds the regressor value for that frame.
"""
import ctypes as C
import json
from pathlib import Path
import time
import numpy as np
import torch
from experiments.evaluate_families import sha256
from experiments.tensorrt_backend import Cuda


class Detector:
    def __init__(self, weights, device='tensorrt'):
        import tensorrt as trt
        self.trt, self.cuda = trt, Cuda()
        self.config = json.loads(Path(weights).read_text()); path = Path(weights).parent / self.config['engine']
        if sha256(path) != self.config['engine_sha256']:
            raise ValueError('engine checksum mismatch')
        self.family = self.config['family']
        logger = trt.Logger(trt.Logger.WARNING); trt.init_libnvinfer_plugins(logger, '')
        self.runtime = trt.Runtime(logger); self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError('engine deserialization failed')
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        mode = lambda n: self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
        self.inputs = [n for n in names if mode(n)]; self.outputs = [n for n in names if not mode(n)]
        expected = {'images'} if self.family == 'yolo' else {'images', 'image_size'}
        if set(self.inputs) != expected or set(self.outputs) != {'detections', 'scale'}:
            raise ValueError('unexpected graph bindings')
        self.stream = C.c_void_p(); self.cuda.call('cudaStreamCreate', C.byref(self.stream))
        self.events = []
        for _ in range(2):
            e = C.c_void_p(); self.cuda.call('cudaEventCreate', C.byref(e)); self.events.append(e)
        self.buffers = {}
        if self.family != 'yolo':
            from torchvision.models.detection.transform import GeneralizedRCNNTransform
            self.transform = GeneralizedRCNNTransform(576, 576, [.406, .456, .485, .5], [.225, .224, .229, .25]).eval()
        self.metadata = dict(backend='TensorRT detector + in-graph AdaScale regressor', family=self.family,
                             tensorrt=trt.__version__, execution_device='Jetson GPU', precision=self.config['precision'],
                             input_order='B,G,R,IR', checkpoint_sha256=self.config['checkpoint_sha256'],
                             regressor_sha256=self.config['regressor_sha256'], engine_sha256=self.config['engine_sha256'],
                             adapter_source_sha256=sha256(__file__), synchronous_return=True)
        self.last_stage_ms = {}; self.last_scale_signal = None

    def _buffer(self, name, size):
        if name not in self.buffers or self.buffers[name][1] < size:
            if name in self.buffers:
                self.cuda.call('cudaFree', self.buffers[name][0])
            p = C.c_void_p(); self.cuda.call('cudaMalloc', C.byref(p), size); self.buffers[name] = (p, size)
        return self.buffers[name][0]

    def run(self, arrays):
        nptype = lambda n: self.trt.nptype(self.engine.get_tensor_dtype(n))
        arrays = {n: np.ascontiguousarray(v, dtype=nptype(n)) for n, v in arrays.items()}
        for n, v in arrays.items():
            if not self.context.set_input_shape(n, v.shape):
                raise ValueError('unsupported shape ' + str(v.shape))
        outputs = {n: np.empty(tuple(self.context.get_tensor_shape(n)), dtype=nptype(n)) for n in self.outputs}
        for n, v in arrays.items():
            ptr = self._buffer(n, v.nbytes); self.context.set_tensor_address(n, ptr.value)
            self.cuda.call('cudaMemcpyAsync', ptr, C.c_void_p(v.ctypes.data), v.nbytes, 1, self.stream)
        for n, v in outputs.items():
            self.context.set_tensor_address(n, self._buffer(n, max(v.nbytes, 4)).value)
        self.cuda.call('cudaEventRecord', self.events[0], self.stream)
        if not self.context.execute_async_v3(self.stream.value):
            raise RuntimeError('TensorRT execute failed')
        self.cuda.call('cudaEventRecord', self.events[1], self.stream)
        for n, v in outputs.items():
            self.cuda.call('cudaMemcpyAsync', C.c_void_p(v.ctypes.data), self.buffers[n][0], v.nbytes, 2, self.stream)
        self.cuda.call('cudaStreamSynchronize', self.stream)
        gpu = C.c_float(); self.cuda.call('cudaEventElapsedTime', C.byref(gpu), *self.events)
        self.gpu_ms = gpu.value
        return outputs

    @torch.inference_mode()
    def infer(self, frame, resolution):
        start = time.monotonic()
        if self.family == 'yolo':
            from fusion.preprocess import to_input, postprocess
            x, lb = to_input(torch.from_numpy(frame), resolution)
            before = time.monotonic(); out = self.run({'images': x.numpy()}); after = time.monotonic()
            detections = postprocess(torch.from_numpy(out['detections']), lb, *frame.shape[:2], conf=.001).numpy()
        else:
            self.transform.min_size = (resolution,); self.transform.max_size = resolution
            x = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).float() / 255
            batch, _ = self.transform([x], None)
            before = time.monotonic()
            out = self.run({'images': batch.tensors.numpy(), 'image_size': np.array(batch.image_sizes[0], np.int64)})
            after = time.monotonic()
            detections = out['detections']; detections = detections[detections[:, 4] > .001].copy()
            mapped = self.transform.postprocess([{'boxes': torch.from_numpy(detections[:, :4])}],
                                                batch.image_sizes, [tuple(frame.shape[:2])])
            detections[:, :4] = mapped[0]['boxes'].numpy()
        self.last_scale_signal = float(np.asarray(out['scale']).reshape(-1)[0])
        self.last_stage_ms = dict(preprocess_ms=(before - start) * 1000, gpu_execute_ms=self.gpu_ms,
                                  shape_transfer_execute_ms=(after - before) * 1000,
                                  postprocess_ms=(time.monotonic() - after) * 1000)
        return detections

    def close(self):
        if self.stream.value:
            self.cuda.call('cudaStreamSynchronize', self.stream)
            for p, _ in self.buffers.values():
                self.cuda.call('cudaFree', p)
            for e in self.events:
                self.cuda.call('cudaEventDestroy', e)
            self.cuda.call('cudaStreamDestroy', self.stream)
            self.stream = C.c_void_p(); self.buffers = {}; self.events = []

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def create(weights, device):
    return Detector(weights, device)
