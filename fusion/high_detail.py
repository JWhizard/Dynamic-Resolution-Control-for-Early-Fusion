"""Higher-detail inference actions with explicit crop and merge accounting."""
import numpy as np
import torch

from fusion.preprocess import detect


ACTIONS = ('fixed:640', 'fixed:960', 'fixed:1280', 'tiles:640')


def tile_windows(height, width):
    """Four overlapping crops: 60% of image width and 62.5% of height."""
    tw = round(width * .6); th = round(height * .625)
    return [(x,y,x+tw,y+th) for y in [0,height-th] for x in [0,width-tw]]


def merge_tiles(detections, max_detections=300, iou=.5):
    from torchvision.ops import batched_nms
    if not len(detections):return detections.reshape(-1,6)
    keep=batched_nms(detections[:,:4],detections[:,4],detections[:,5],iou)
    return detections[keep[:max_detections]]


@torch.inference_mode()
def infer(model, frame_gpu, action):
    """Return native xyxy/conf/class boxes; cropping/merge are inside the call."""
    if action.startswith('fixed:'):
        return detect(model,frame_gpu,int(action.split(':')[1]),conf=.001)
    if action!='tiles:640':raise ValueError('Unknown high-detail action: '+action)
    h,w=frame_gpu.shape[:2];rows=[]
    for x1,y1,x2,y2 in tile_windows(h,w):
        d=detect(model,frame_gpu[y1:y2,x1:x2].contiguous(),640,conf=.001).clone()
        d[:,[0,2]]+=x1;d[:,[1,3]]+=y1
        # Avoid truncated boxes at internal crop edges. The overlapping neighbor
        # covers this band; preserve centers near the actual image boundary.
        cx=(d[:,0]+d[:,2])/2;cy=(d[:,1]+d[:,3])/2
        keep=((cx>=x1+32) if x1 else torch.ones(len(d),dtype=torch.bool,device=d.device))
        if x2<w:keep &= cx<x2-32
        if y1:keep &= cy>=y1+32
        if y2<h:keep &= cy<y2-32
        rows.append(d[keep])
    return merge_tiles(torch.cat(rows))
