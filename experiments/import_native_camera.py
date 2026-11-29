"""Pair recorded hardware timestamps and apply the existing camera CSV transform.

Timestamp proximity and application of an existing transform are recorded, not
asserted to prove synchronized exposure or correct physical registration.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def thermal_grayscale(frame):
    if frame.ndim==2:return frame.copy()
    # Match the C++ fusion service's integer BGR coefficients, rather than
    # relying on a decoder's potentially different grayscale conversion.
    bgr=frame[...,:3].astype(np.int32)
    return ((29*bgr[...,0]+150*bgr[...,1]+77*bgr[...,2])//256).astype(np.uint8)


def pair_times(rgb,thermal,tolerance_ns=50_000_000):
    i=j=0;pairs=[]
    while i<len(rgb) and j<len(thermal):
        delta=rgb[i]['timestamp_ns']-thermal[j]['timestamp_ns']
        if abs(delta)<=tolerance_ns:pairs.append((rgb[i],thermal[j]));i+=1;j+=1
        elif delta<0:i+=1
        else:j+=1
    return pairs


def calibration_maps(shape,thermal_shape,record):
    h,w=shape;th,tw=thermal_shape
    cx,cy=np.float32(w*.5),np.float32(h*.5);s=np.float32(record['scale']);theta=float(np.float32(record['theta']))*math.pi/180
    alpha=s*np.float32(math.cos(theta));beta=s*np.float32(math.sin(theta))
    tx=(np.float32(1)-alpha)*cx-beta*cy+np.float32(record['tx'])
    ty=beta*cx+(np.float32(1)-alpha)*cy+np.float32(record['ty'])
    determinant=alpha*alpha+beta*beta
    if determinant<1e-6:raise ValueError('Singular calibration')
    y,x=np.indices((h,w),dtype=np.float32);dx=x-tx;dy=y-ty
    sx=(alpha*dx-beta*dy)/determinant;sy=(beta*dx+alpha*dy)/determinant
    # C++ std::lround uses halfway away from zero, not NumPy banker's rounding.
    sx=np.where(sx>=0,np.floor(sx+.5),np.ceil(sx-.5)).astype(np.int32)
    sy=np.where(sy>=0,np.floor(sy+.5),np.ceil(sy-.5)).astype(np.int32)
    mask=(sx>=0)&(sy>=0)&(sx<tw)&(sy<th)
    yy,xx=np.nonzero(mask)
    if not len(xx):raise ValueError('No overlapping calibration pixels')
    box=(slice(yy.min(),yy.max()+1),slice(xx.min(),xx.max()+1))
    return sx[box],sy[box],mask[box],box


def apply_maps(rgb,ir,maps):
    sx,sy,mask,box=maps;warped=np.zeros(mask.shape,np.uint8)
    samples=ir[sy[mask],sx[mask]];lo=int(samples.min());hi=int(samples.max())
    warped[mask]=((samples.astype(np.int32)-lo)*255//max(1,hi-lo)).astype(np.uint8)
    return np.ascontiguousarray(rgb[box]),warped


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--session',type=Path,required=True)
    p.add_argument('--calibration-csv',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();status=json.loads((a.session/'status.json').read_text())
    if status['stage']!='completed':raise ValueError('Only import a completed recording')
    if json.loads((a.session/'calibration.json').read_text())['enabled']:raise ValueError('This importer requires the saved CSV calibration mode')
    a.output.mkdir(parents=True,exist_ok=False);native=Path((a.session/'native_directory.txt').read_text().strip())
    with (native/'metadata.csv').open() as f:metadata=list(csv.DictReader(f))
    with a.calibration_csv.open() as f:calibrations=list(csv.DictReader(f))
    rows={};missing=Counter();fallback=Counter()
    for sensor in ['RGB','THERMAL']:
        files={}
        for path in (native/'PNG'/sensor).glob('*.png'):
            match=re.match(r'(\d+)_.*_ns(\d+)\.png$',path.name)
            if match:
                identifier=int(match[1])
                if identifier in files:raise ValueError('Duplicate saved sensor frame ID')
                files[identifier]=(path,int(match[2]))
        chosen=[]
        for r in metadata:
            if r['camera_type']!=sensor:continue
            if r['timestamp_source']!='HARDWARE':fallback[sensor]+=1;continue
            if int(r['frame_id']) not in files:missing[sensor]+=1;continue
            path,timestamp=files[int(r['frame_id'])]
            chosen.append(dict(timestamp_ns=timestamp,path=path,metadata=r))
        rows[sensor]=sorted(chosen,key=lambda r:r['timestamp_ns'])
    pairs=pair_times(rows['RGB'],rows['THERMAL'])
    if not pairs:raise ValueError('No hardware-timestamp pairs within 50 ms')
    frames=[];cache={};origin=max(pairs[0][0]['timestamp_ns'],pairs[0][1]['timestamp_ns'])
    for index,(visible,thermal) in enumerate(pairs):
        rgb=cv2.imread(str(visible['path']));raw_ir=cv2.imread(str(thermal['path']),cv2.IMREAD_UNCHANGED)
        if rgb is None or raw_ir is None:raise ValueError('Corrupt saved frame')
        ir=thermal_grayscale(raw_ir)
        zoom=float(visible['metadata']['zoom']);nearest=min(calibrations,key=lambda c:abs(float(c['z'])-zoom))
        key=(rgb.shape[:2],ir.shape,str(nearest))
        if key not in cache:cache[key]=calibration_maps(rgb.shape[:2],ir.shape,nearest)
        aligned_rgb,aligned_ir=apply_maps(rgb,ir,cache[key]);entry=dict(id=index,sequence=a.output.name,scene='unannotated',
            environment='current_view_not_independently_verified',timestamp_s=(max(visible['timestamp_ns'],thermal['timestamp_ns'])-origin)/1e9,
            hardware_skew_ms=abs(visible['timestamp_ns']-thermal['timestamp_ns'])/1e6,zoom=zoom,
            rgb_source_sha256=sha(visible['path']),thermal_source_sha256=sha(thermal['path']),calibration_row=nearest)
        for name,image in [('rgb',aligned_rgb),('thermal',aligned_ir)]:
            path=a.output/f'{name}_{index:06d}.jpg'
            if not cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,95]):raise OSError('Image write failed')
            entry[name]=path.name;entry[name+'_sha256']=sha(path)
        frames.append(entry)
        if (index+1)%250==0:print('Imported',index+1,'/',len(pairs),flush=True)
    skews=[f['hardware_skew_ms'] for f in frames]
    manifest=dict(schema_version=1,dataset='M364C native recording paired by hardware timestamp',frames=frames,labels=None,
        timestamp_kind='recorded hardware timestamp; source provenance only',registered=False,calibration_applied=True,
        registration_verified=False,hardware_synchronization_verified=False,coco_annotations=None,
        native_directory=str(native),calibration_csv_sha256=sha(a.calibration_csv),metadata_sha256=sha(native/'metadata.csv'),
        source_sha256=sha(__file__),tolerance_ms=50,unpaired={s:len(rows[s])-len(pairs) for s in rows},
        missing_files=dict(missing),excluded_fallback_sources=dict(fallback),
        pairing_skew_ms=dict(median=float(np.median(skews)),p95=float(np.percentile(skews,95)),max=max(skews)),
        limitations=['Single current indoor view at initial check; not three independent varied sessions','No human ground truth',
            'Timestamp proximity does not prove synchronized exposure','Existing calibration applied without independent registration verification',
            'JPEG export of recorded PNGs; original PNGs retained','Unpaired frames excluded; do not treat exclusions as detector dropped frames'])
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (a.output/'summary.json').write_text(json.dumps({k:v for k,v in manifest.items() if k!='frames'}|dict(pairs=len(frames),span_s=frames[-1]['timestamp_s']),indent=2)+'\n')


if __name__=='__main__':main()
