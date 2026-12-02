"""Freeze a KAIST fine-tuning split from the official training sets (set00-set05).

Rules fixed before any KAIST training or test scoring:
- Training frames: official train-all-02 list (every 2nd frame), minus validation videos.
- Validation: whole videos, never frames from a training video. The last video of every
  training set with more than one video (set00/V008, set01/V005, set02/V004, set03/V001,
  set04/V001); frames from the official train-all-04 list of those videos.
- Labels: sanitized training annotations (annotations-xml-new-sanitized); 'person' boxes
  only, mapped to the M3FD 'People' class (index 4) so every downstream detector, engine,
  adapter and scorer keeps its six-class contract. 'people', 'cyclist' and 'person?' are
  not used as training targets.
- The official test sets (set06-set11) are never read by this script.

Writes an Ultralytics paired layout (images/, thermal/, labels/ per split; JPEG symlinks),
dataset.yaml, a grouped split file for the Torchvision families, and plan.json.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import yaml

NAMES = ['Bus', 'Car', 'Lamp', 'Motorcycle', 'People', 'Truck']
PEOPLE = 4
TRAIN_SETS = ['set00', 'set01', 'set02', 'set03', 'set04', 'set05']
NIGHT_SETS = {'set03', 'set04', 'set05'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def validation_videos(root):
    chosen = []
    for s in TRAIN_SETS:
        videos = sorted(p.name for p in (root / 'images' / s).iterdir() if p.is_dir())
        if len(videos) > 1:
            chosen.append(f'{s}/{videos[-1]}')
    return chosen


def boxes(xml_path):
    tree = ET.fromstring(xml_path.read_bytes())
    w, h = int(tree.findtext('size/width')), int(tree.findtext('size/height'))
    out, other = [], Counter()
    for obj in tree.findall('object'):
        name = obj.findtext('name')
        if name not in ['person', 'people', 'person?', 'cyclist']:
            raise ValueError(f'unknown label {name} in {xml_path}')
        if name != 'person':
            other[name] += 1
            continue
        b = obj.find('bndbox')
        x, y, bw, bh = [float(b.findtext(k)) for k in ['x', 'y', 'w', 'h']]
        x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
        if x2 > x1 and y2 > y1:
            out.append((x1, y1, x2, y2))
    return w, h, out, other


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--root', type=Path, required=True, help='extracted kaist-cvpr15 directory')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    val_videos = validation_videos(a.root)
    lists = {k: (a.root / 'imageSets' / f'{k}.txt').read_text().split() for k in ['train-all-02', 'train-all-04']}
    for k, v in lists.items():
        if any(x.split('/')[0] not in TRAIN_SETS for x in v):
            raise ValueError(f'{k} contains non-training sets')
    def video(x): return '/'.join(x.split('/')[:2])
    splits = dict(train=[x for x in lists['train-all-02'] if video(x) not in val_videos],
                  val=[x for x in lists['train-all-04'] if video(x) in val_videos])
    if {video(x) for x in splits['train']} & {video(x) for x in splits['val']}:
        raise ValueError('video leakage')
    data = a.output / 'data'
    stats = {}
    groups = {}
    for split, frames in splits.items():
        count, people, other, empty = 0, 0, Counter(), 0
        for x in frames:
            s, v, i = x.split('/')
            stem = f'{s}_{v}_{i}'
            rgb = a.root / 'images' / s / v / 'visible' / f'{i}.jpg'
            ir = a.root / 'images' / s / v / 'lwir' / f'{i}.jpg'
            if not rgb.is_file() or not ir.is_file():
                raise ValueError(f'missing pair {x}')
            w, h, bb, oth = boxes(a.root / 'annotations-xml-new-sanitized' / s / v / f'{i}.xml')
            for folder, src in [('images', rgb), ('thermal', ir)]:
                dst = data / folder / split / f'{stem}.jpg'
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(src)
            lines = [f'{PEOPLE} {(x1 + x2) / 2 / w:.8f} {(y1 + y2) / 2 / h:.8f} {(x2 - x1) / w:.8f} {(y2 - y1) / h:.8f}'
                     for x1, y1, x2, y2 in bb]
            dst = data / 'labels' / split / f'{stem}.txt'
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text('\n'.join(lines) + ('\n' if lines else ''))
            groups[stem] = f'{s}/{v}'
            count += 1; people += len(bb); other.update(oth); empty += not bb
        stats[split] = dict(frames=count, person_boxes=people, frames_without_person=empty, unused_labels=dict(other),
                            videos=sorted({video(x) for x in frames}),
                            night_frames=sum(x.split('/')[0] in NIGHT_SETS for x in frames))
        print(json.dumps({split: {k: v for k, v in stats[split].items() if k != 'videos'}}), flush=True)
    (a.output / 'dataset.yaml').write_text(yaml.safe_dump(
        dict(path=str(data), train='images/train', val='images/val', channels=4, names=NAMES), sort_keys=False))
    stems = {k: [f"{x.replace('/', '_')}" for x in v] for k, v in splits.items()}
    (a.output / 'splits.json').write_text(json.dumps(dict(splits=dict(train=stems['train'], val=stems['val'], test=[]),
                                                          groups=groups)))
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(), dataset='KAIST multispectral pedestrian, official training sets',
                rules=__doc__, validation_videos=val_videos, stats=stats, class_names=NAMES, person_class_index=PEOPLE,
                channel_order='B,G,R,IR', test_sets_read=False,
                list_sha256={k: sha256(a.root / 'imageSets' / f'{k}.txt') for k in lists},
                source_sha256=sha256(__file__))
    (a.output / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    print('prepared', a.output, flush=True)


if __name__ == '__main__':
    main()
