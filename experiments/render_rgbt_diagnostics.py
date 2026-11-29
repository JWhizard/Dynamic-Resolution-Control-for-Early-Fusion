"""Render reproducible development examples from an explicitly supplied image cache.

Uses only validation manifests and diagnostics. Run --select-only first; copy
the listed RGB/thermal files to --images using their manifest-relative names.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def choose_examples(errors):
    chosen=[]; used=set()
    # One typical missed instance per pedestrian sequence, then contrasting cases.
    for seq in sorted({r['sequence'] for r in errors}):
        rows=[r for r in errors if r['sequence']==seq and r['reason']!='matched_at_conf25']
        if not rows: continue
        median=float(np.median([r['area'] for r in rows]))
        row=min(rows,key=lambda r:(abs(r['area']-median),r['image_id'],r['annotation_id']))
        chosen.append(row);used.add(row['image_id'])
    for reason in ['matched_at_conf25','correct_class_overlap_only_at_lower_confidence','overlap_only_with_another_class']:
        rows=[r for r in errors if r['reason']==reason and r['image_id'] not in used]
        if rows:
            median=float(np.median([r['area'] for r in rows]))
            row=min(rows,key=lambda r:(abs(r['area']-median),r['image_id'],r['annotation_id']))
            chosen.append(row);used.add(row['image_id'])
    return chosen


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--artifacts',type=Path,required=True)
    p.add_argument('--diagnostics',type=Path,required=True);p.add_argument('--images',type=Path,required=True)
    p.add_argument('--select-only',action='store_true');a=p.parse_args()
    read=lambda path:json.loads(path.read_text())
    frames={f['image_id']:f for f in read(a.artifacts/'val_manifest.json')['frames']}
    chosen=choose_examples(read(a.diagnostics/'pedestrian_errors.json'))
    selection=[]
    for row in chosen:
        frame=frames[row['image_id']]
        selection.append(dict(**row,files={k:str(Path(frame[k]).relative_to(Path(frame[k]).parents[3])) for k in ['rgb','thermal']}))
    (a.diagnostics/'example_selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    if a.select_only:return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    predictions=defaultdict(list)
    for row in read(a.artifacts/'development/fixed-640_predictions.json'):predictions[row['image_id']].append(row)
    image_audit=[]
    fig,axes=plt.subplots(len(selection),2,figsize=(10,len(selection)*2.8),squeeze=False)
    labels={'matched_at_conf25':'Matched at 0.25',
        'correct_class_overlap_only_at_lower_confidence':'Only a low confidence\npedestrian box overlaps',
        'overlap_only_with_another_class':'Only another class overlaps',
        'no_correct_class_box_at_iou_0.1':'No pedestrian box\nat IoU 0.1',
        'correct_class_box_has_iou_0.1_to_0.5':'Poorly localized\npedestrian box'}
    for index,row in enumerate(selection):
        for channel,relative in row['files'].items():
            sha=hashlib.sha256((a.images/relative).read_bytes()).hexdigest()
            if sha!=frames[row['image_id']][channel+'_sha256']:raise ValueError('Selected image hash mismatch')
            image_audit.append(dict(image_id=row['image_id'],channel=channel,path=relative,sha256=sha))
        rgb=cv2.imread(str(a.images/row['files']['rgb']));ir=cv2.imread(str(a.images/row['files']['thermal']),0)
        if rgb is None or ir is None:raise ValueError('Missing selected image pair')
        x,y,w,h=row['bbox'];cx,cy=x+w/2,y+h/2
        bounds=(max(0,cx-55),min(rgb.shape[1],cx+55),min(rgb.shape[0],cy+45),max(0,cy-45))
        for column,image in enumerate([rgb[...,::-1],ir]):
            ax=axes[index,column];ax.imshow(image,cmap='gray' if column else None,interpolation='nearest')
            ax.add_patch(Rectangle((x,y),w,h,fill=False,color='#00df73',lw=2,label='GT pedestrian'))
            candidate=[q for q in predictions[row['image_id']] if q['category_id']==3 and q['score']>=.25]
            # Blue dashed box: strongest IoU pedestrian candidate, including low confidence.
            near=[q for q in predictions[row['image_id']] if q['category_id']==3]
            if near:
                from experiments.analyze_rgbt_development import pairwise_iou
                overlaps=pairwise_iou([row['bbox']],[q['bbox'] for q in near])[0]
                best=near[int(np.argmax(overlaps))]
                if float(np.max(overlaps))>=.1:
                    px,py,pw,ph=best['bbox'];ax.add_patch(Rectangle((px,py),pw,ph,fill=False,color='#28a7ff',ls='--',lw=1.5))
                    ax.text(px,py-1,f"person {best['score']:.3f}",color='#28a7ff',fontsize=8,
                            bbox=dict(facecolor='black',alpha=.6,pad=1,edgecolor='none'))
            for q in candidate:
                px,py,pw,ph=q['bbox'];ax.add_patch(Rectangle((px,py),pw,ph,fill=False,color='#ff9028',lw=1))
            ax.set_xlim(bounds[:2]);ax.set_ylim(bounds[2:]);ax.set_xticks([]);ax.set_yticks([])
            if column==0:
                ax.set_title(f"{row['sequence']} · frame {Path(frames[row['image_id']]['rgb']).stem} · GT {w:g}×{h:g}px",fontsize=10)
                ax.set_ylabel(labels.get(row['reason'],row['reason']),fontsize=8)
            else:ax.set_title(f"Thermal · best person IoU {row['best_person_iou']:.2f}",fontsize=10)
    fig.suptitle('Validation examples at fixed 640\nGreen: selected GT · orange: pedestrian confidence ≥0.25 · blue dashed: best overlapping pedestrian',fontsize=11)
    fig.tight_layout(rect=(0,0,1,.965));fig.savefig(a.diagnostics/'examples.png',dpi=180);plt.close(fig)
    (a.diagnostics/'example_image_audit.json').write_text(json.dumps(dict(images=image_audit,
        render_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),holdout_opened=False),indent=2)+'\n')


if __name__=='__main__':main()
