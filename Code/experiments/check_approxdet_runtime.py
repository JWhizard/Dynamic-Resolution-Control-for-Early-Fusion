"""CPU compatibility check of original ApproxDet assets, not a benchmark reproduction.

Compatible with the isolated Python3.7/TensorFlow1.15 environment. The supplied
ImageNet-VID case archive is unavailable; one existing M3FD RGB frame checks graph
execution only. TX2 latency predictors are not valid workstation measurements.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--splits',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    allowed=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,allowed[-12:-8])
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4'
    os.chdir(str(a.upstream));sys.path.insert(0,str(a.upstream))
    import numpy as np
    import tensorflow as tf
    from PIL import Image
    from utils_approxdet.detection_helper import load_graph_from_file
    from utils_approxdet.scheduler import Scheduler
    result=dict(scope='Compatibility only; original ImageNet-VID case is unavailable; not a full system reproduction',
        device='CPU only; GPU disabled',tensorflow=tf.__version__,numpy=np.__version__,python=sys.version,
        source_sha256=sha(__file__),models={p.name:sha(p) for p in (a.upstream/'models').glob('*.pb')},
        original_case_executed=False,hardware_latency_models_reprofiled=False,outputs=[])
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            scheduler=Scheduler();scheduler.schedule(dict(gpu_level=0,cpu_level=0,mem_bw_level=0),480,640)
        result['scheduler_config']=scheduler.config;result['scheduler_profiles_loaded']=True
        stem=json.loads(a.splits.read_text())['splits']['val'][0]
        image_path=a.data_root/'Vis'/(stem+'.png');image=np.array(Image.open(str(image_path)).convert('RGB'),dtype=np.uint8)
        result['input_sha256']=sha(image_path);result['input_source']='First M3FD validation RGB image, not an original ApproxDet case'
        graph=load_graph_from_file(str(a.upstream/'models/ApproxDet.pb'))
        config=tf.compat.v1.ConfigProto(device_count={'GPU':0},intra_op_parallelism_threads=4,inter_op_parallelism_threads=1)
        with tf.compat.v1.Session(graph=graph,config=config) as sess:
            output={k:graph.get_tensor_by_name(k+':0') for k in ['num_detections','detection_boxes','detection_scores','detection_classes']}
            for shape,nprop in [(224,10),(320,50),(576,100)]:
                start=time.monotonic();data=sess.run(output,feed_dict={graph.get_tensor_by_name('image_tensor:0'):image[None],
                    graph.get_tensor_by_name('ApproxDet_num_proposals:0'):nprop,graph.get_tensor_by_name('ApproxDet_min_dim:0'):shape})
                if not all(np.isfinite(v).all() for v in data.values()):raise ValueError('Nonfinite original graph outputs')
                result['outputs'].append(dict(shape=shape,nprop=nprop,num_detections=float(data['num_detections'][0]),wall_seconds=time.monotonic()-start))
        result['stage']='compatibility_passed'
    except BaseException as error:
        result.update(stage='compatibility_failed',error=repr(error));raise
    finally:(a.output/'status.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
