import numpy as np
import torch
from fusion.high_detail import tile_windows,merge_tiles,infer


def test_windows_cover_native_image_with_overlapping_internal_margin():
    cover=np.zeros((512,640),dtype=int)
    for x1,y1,x2,y2 in tile_windows(512,640):
        cover[y1+(32 if y1 else 0):y2-(32 if y2<512 else 0),x1+(32 if x1 else 0):x2-(32 if x2<640 else 0)]+=1
    assert cover.min()>=1
    assert tile_windows(512,640)==[(0,0,384,320),(256,0,640,320),(0,192,384,512),(256,192,640,512)]


def test_merge_suppresses_same_class_duplicates_but_preserves_other_classes():
    d=torch.tensor([[1,1,9,9,.9,3],[1,1,9,9,.8,3],[1,1,9,9,.7,1]])
    assert merge_tiles(d).shape==(2,6)
    assert list(merge_tiles(d)[:,5])==[3,1]
    assert merge_tiles(torch.empty(0,6)).shape==(0,6)


def test_crop_detections_are_restored_to_native_coordinates(monkeypatch):
    def fake(model,frame,res,conf):return torch.tensor([[70,70,90,90,.9,3]])
    monkeypatch.setattr('fusion.high_detail.detect',fake)
    out=infer(None,torch.zeros((512,640,4),dtype=torch.uint8),'tiles:640')
    assert {tuple(map(int,row[:4])) for row in out}=={(70,70,90,90),(326,70,346,90),(70,262,90,282),(326,262,346,282)}
