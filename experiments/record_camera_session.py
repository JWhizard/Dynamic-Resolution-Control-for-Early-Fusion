"""Bounded native M364C recording through the existing C++ server.

Owns only the session it starts, restores unchanged recording settings, never
moves the camera, and reports timestamp provenance without asserting sensor sync.
"""
import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import signal
import time
import urllib.request

import numpy as np


def clock_summary(rows):
    streams=defaultdict(list);sources=defaultdict(Counter)
    for row in rows:
        stream=row['camera_type'];streams[stream].append(int(row['timestamp_ms']))
        sources[stream][row['timestamp_source']]+=1
    result=dict(timestamp_sources={k:dict(v) for k,v in sources.items()},streams={})
    for stream,values in streams.items():
        dt=np.diff(values)
        result['streams'][stream]=dict(frames=len(values),span_s=(max(values)-min(values))/1000,
            nonincreasing_timestamps=int(np.count_nonzero(dt<=0)),median_interval_ms=float(np.median(dt)) if len(dt) else None)
    result['hardware_synchronization_verified']=False
    result['reason']='Metadata provenance and clock consistency alone do not establish synchronized exposure or geometric registration.'
    return result


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--server',default='http://127.0.0.1:8080');p.add_argument('--seconds',type=float,default=600)
    p.add_argument('--fps',type=float,default=5);a=p.parse_args()
    if not 1<=a.seconds<=900 or not 0<a.fps<=10:p.error('Use 1–900 seconds and >0–10 save FPS')
    a.output.mkdir(parents=True,exist_ok=False);base=(a.output/'native').resolve();base.mkdir()
    def api(path,payload=None):
        data=json.dumps(payload).encode() if payload is not None else None
        req=urllib.request.Request(a.server+path,data=data,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=8) as response:return json.load(response)
    def status(stage,**fields):
        value=dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),**fields)
        temp=a.output/'status.tmp';temp.write_text(json.dumps(value,indent=2));temp.replace(a.output/'status.json');print(json.dumps(value),flush=True)
    initial=api('/api/status')
    if initial['recording']:raise ValueError('Another recording is active; leave it running')
    if not initial['connected']:raise ValueError('Camera is not connected')
    settings=api('/api/recording/settings');owned=None;started=False
    (a.output/'plan.json').write_text(json.dumps(dict(seconds=a.seconds,save_fps=a.fps,scene='current indoor view; unannotated',
        original_base_path=initial['base_path'],original_recording_settings=settings,
        physical_scene_control=False,pan_tilt_zoom_changed=False,synchronization_verified=False,labels=None),indent=2)+'\n')
    try:
        (a.output/'calibration.json').write_text(json.dumps(api('/api/fusion/calibration'),indent=2)+'\n')
        api('/api/recording/directory',dict(path=str(base)))
        api('/api/recording/settings',dict(save_fps=a.fps,source='ethernet'))
        if api('/api/status')['recording']:raise ValueError('A recording started concurrently')
        api('/api/recording/start',dict(source='ethernet',create_zoom_directory=False));started=True
        active=api('/api/status');owned=active['output_dir']
        if not Path(owned).is_relative_to(base):raise ValueError('Unexpected recording destination')
        (a.output/'native_directory.txt').write_text(owned+'\n');origin=time.monotonic()
        def interrupted(*_):raise KeyboardInterrupt('Recording interrupted')
        signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
        while time.monotonic()-origin<a.seconds:
            state=api('/api/status')
            if not state['recording'] or state['output_dir']!=owned:raise ValueError('Recording changed externally')
            debug=state.get('recording_debug',{})
            status('recording',elapsed_s=time.monotonic()-origin,requested_seconds=a.seconds,output_dir=owned,
                metadata_entries=debug.get('metadata_entries'),bytes_written=state.get('bytes_written'),debug=debug)
            if time.monotonic()-origin>30 and debug.get('metadata_entries',0)==0:raise ValueError('No recorded metadata after 30 seconds')
            time.sleep(min(5,max(0,a.seconds-(time.monotonic()-origin))))
    except BaseException as error:
        status('failed',error=repr(error),output_dir=owned);raise
    finally:
        state=api('/api/status')
        if started and state['recording'] and ((owned and state['output_dir']==owned) or (owned is None and Path(state['output_dir']).is_relative_to(base))):
            api('/api/recording/stop',{})
        state=api('/api/status')
        if not state['recording'] and Path(state['base_path'])==base:
            api('/api/recording/directory',dict(path=initial['base_path']))
            now=api('/api/recording/settings')
            if now.get('save_fps')==a.fps and now.get('source')=='ethernet':api('/api/recording/settings',settings)
    with (Path(owned)/'metadata.csv').open() as f:rows=list(csv.DictReader(f))
    summary=clock_summary(rows);summary['output_dir']=owned
    summary['files_by_extension']=dict(Counter(p.suffix.lower() for p in Path(owned).rglob('*') if p.is_file()))
    if not rows or len(summary['streams'])<2:raise ValueError('Recording did not save both sensors')
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    status('completed',**summary)


if __name__=='__main__':main()
