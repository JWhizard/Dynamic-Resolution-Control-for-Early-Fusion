"""Render a saved FLIR M364C controller replay (detections + chosen resolutions) as a GIF; no new inference.

  python figures/make_m364c_controller_gif.py --run RUN.json --manifest paired_affine/manifest.json \
      --output figures/m364c_outdoor_controller_detections.gif [--speed 2]

Frame display times follow the recorded RGB timestamps divided by --speed.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--speed', type=float, default=2.0)
    p.add_argument('--confidence', type=float, default=0.25)
    p.add_argument('--stride', type=int, default=1, help='render every Nth processed frame (the trace keeps all)')
    p.add_argument('--scale', type=float, default=1.0, help='resize the rendered GIF to keep its file size down')
    p.add_argument('--show-pan', action='store_true', help='show the recorded pan angle next to source time')
    p.add_argument('--note', default='outdoor, 2.5× zoom', help='scene note in the subtitle')
    p.add_argument('--theme', choices=['dark', 'light'], default='dark', help='light = white background')
    p.add_argument('--text-color', help='override every text color (title, labels, tiles, badge, axis), e.g. #000000')
    p.add_argument('--no-metrics', action='store_true', help='omit the four metric tiles (the trace moves up)')
    p.add_argument('--no-badge', action='store_true', help='omit the top-right "N px INPUT" badge (the trace still shows it)')
    p.add_argument('--no-footnote', action='store_true', help='omit the protocol sentence under the trace')
    p.add_argument('--no-title', action='store_true', help='omit the title and subtitle (layout moves up)')
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Output exists; choose a new name (existing animations are preserved)')
    run = json.loads(a.run.read_text())
    manifest = json.loads(a.manifest.read_text())
    rows = run['rows']
    frames = manifest['frames']
    font = '/usr/share/fonts/truetype/dejavu/DejaVuSans'
    F = {size: ImageFont.truetype(font + suffix + '.ttf', size)
         for size, suffix in [(12, ''), (14, ''), (16, ''), (23, '-Bold')]}
    names = ['Bus', 'Car', 'Lamp', 'Motorcycle', 'Person', 'Truck']
    if a.theme == 'light':
        bg, ink, muted, accent = '#ffffff', '#0b1220', '#4a5a70', '#0b8a7a'
        badge_fill, tile_fill, grid, cursor = '#dff5f1', '#eef2f7', '#d5dde8', '#8aa0b4'
        colors = ['#e07b12', '#1f7fd1', '#c9a400', '#b84fc4', '#0fb39c', '#7b55d6']
    else:
        bg, ink, muted, accent = '#0b1220', '#edf4ff', '#a7b8d1', '#54e2ce'
        badge_fill, tile_fill, grid, cursor = '#173a3b', '#142136', '#23354b', '#65879a'
        colors = ['#ffae52', '#63beff', '#ffe87d', '#ec98f3', '#54e2ce', '#c4a1ff']
    with Image.open(a.manifest.parent / frames[0]['rgb']) as im0:
        nw, nh = im0.size
    pw = 516
    ph = round(pw * nh / nw)
    if a.text_color:
        ink = muted = a.text_color
    badge_text = a.text_color or accent
    # Without the title the panel labels share the top row with the resolution badge.
    top, label_y, badge = (58, 26, (870, 10, 1078, 48)) if a.no_title else (114, 90, (830, 15, 1078, 73))
    y_metrics = top + ph + 18
    trace_top = top + ph + 24 if a.no_metrics else y_metrics + 94
    trace_bottom = trace_top + 69
    width, height = 1100, trace_bottom + (14 if a.no_footnote else 46)
    actions = [480, 544, 576, 640]
    trace_left, trace_right = 72, 1068
    t_end = frames[rows[-1]['frame_index']]['timestamp_s']

    def tx(t):
        return trace_left + t / t_end * (trace_right - trace_left)

    def ty(res):
        return trace_bottom - (res - 480) / 160 * (trace_bottom - trace_top)

    animation, durations, preview, best = [], [], None, -1
    for k, row in enumerate(rows):
        if k % a.stride:
            continue
        frame = frames[row['frame_index']]
        im = Image.new('RGB', (width, height), bg)
        draw = ImageDraw.Draw(im)
        if not a.no_title:
            draw.text((22, 17), 'ADAPTIVE RESOLUTION  /  RGB + THERMAL', font=F[23], fill=ink)
            draw.text((23, 53), 'YOLO26n  ·  guarded controller (100 ms budget)  ·  own FLIR M364C, ' + a.note,
                      font=F[14], fill=muted)
        if not a.no_badge:
            draw.rounded_rectangle(badge, radius=12, fill=badge_fill)
            draw.text(((badge[0] + badge[2]) / 2, (badge[1] + badge[3]) / 2), f"{row['resolution']} px  INPUT",
                      font=F[23], fill=badge_text, anchor='mm')
        dets = [d for d in row['detections'] if d[4] >= a.confidence and d[2] > d[0] and d[3] > d[1]]
        for kind, x, label in [('rgb', 22, 'VISIBLE / RGB (HD-SDI)'), ('thermal', 562, 'THERMAL (aligned to RGB)')]:
            with Image.open(a.manifest.parent / frame[kind]) as src:
                image = src.convert('RGB').resize((pw, ph), Image.LANCZOS)
            bd = ImageDraw.Draw(image)
            for x1, y1, x2, y2, conf, cls in sorted(dets, key=lambda d: d[5] == 4):
                cls = int(cls)
                color = colors[cls]
                box = (max(0, x1 * pw / nw), max(0, y1 * ph / nh), min(pw - 1, x2 * pw / nw), min(ph - 1, y2 * ph / nh))
                bd.rectangle(box, outline=color, width=3 if cls == 4 else 2)
                text = f'{names[cls]} {conf:.2f}'
                tw = bd.textlength(text, font=F[12])
                left = min(box[0], max(0, pw - 1 - tw - 8))
                tp = max(0, box[1] - 19)
                bd.rectangle((left, tp, left + tw + 7, tp + 18), fill=bg)
                bd.text((left + 3, tp + 1), text, font=F[12], fill=color)
            draw.text((x, label_y), label, font=F[14], fill=muted)
            im.paste(image, (x, top))
        draw = ImageDraw.Draw(im)
        switches = sum(r0['resolution'] != r1['resolution'] for r0, r1 in zip(rows[:k], rows[1:k + 1]))
        metrics = [(('SOURCE TIME · PAN', f"{frame['timestamp_s']:.1f} s · {frame['pan']:.0f}°") if a.show_pan
                    else ('SOURCE TIME', f"{frame['timestamp_s']:.1f} s")), ('DETECTIONS ≥ 0.25', str(len(dets))),
                   ('SERVICE TIME', f"{row['service_ms']:.0f} ms"), ('RESOLUTION CHANGES', str(switches))]
        for x, (label, value) in ([] if a.no_metrics else zip([22, 292, 562, 832], metrics)):
            draw.rounded_rectangle((x, y_metrics, x + 246, y_metrics + 68), radius=9, fill=tile_fill)
            draw.text((x + 12, y_metrics + 7), label, font=F[12], fill=muted)
            draw.text((x + 12, y_metrics + 27), value, font=F[23], fill=ink)
        for res in actions:
            y = ty(res)
            draw.line((trace_left, y, trace_right, y), fill=grid)
            draw.text((24, y - 7), str(res), font=F[12], fill=muted)
        pts = [(tx(frames[r['frame_index']]['timestamp_s']), ty(r['resolution'])) for r in rows[:k + 1]]
        for p0, p1 in zip(pts, pts[1:]):
            draw.line((p0, (p1[0], p0[1]), p1), fill=accent, width=3)
        x, y = pts[-1]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=ink)
        draw.line((x, trace_top - 4, x, trace_bottom + 4), fill=cursor)
        if not a.no_footnote:
            draw.text((22, trace_bottom + 20),
                      f'Offline Jetson replay of a recorded clip at {a.speed:g}× speed · boxes ≥ {a.confidence} · unlabeled; '
                      f'thermal is the nearest frame (median {manifest["pair_skew_ms"]["median"]:.0f} ms away)',
                      font=F[12], fill=muted)
        # Preview: the frame with the most detections in the first half.
        if len(dets) > best:
            best, preview = len(dets), im.copy()
        nxt = (frames[rows[k + a.stride]['frame_index']]['timestamp_s'] if k + a.stride < len(rows)
               else frame['timestamp_s'] + a.stride * 0.25)
        durations.append(max(40, round((nxt - frame['timestamp_s']) * 1000 / a.speed)))
        if a.scale != 1:
            im = im.resize((round(width * a.scale), round(height * a.scale)), Image.LANCZOS)
        animation.append(im.quantize(colors=192, method=Image.MEDIANCUT))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    animation[0].save(a.output, save_all=True, append_images=animation[1:], duration=durations, loop=0,
                      optimize=False, disposal=2)
    preview.save(a.output.with_suffix('.png'))
    summary = run['summary']
    meta = dict(run=str(a.run), manifest=str(a.manifest), capture=manifest.get('capture'),
                rendered_frames=len(animation), duration_seconds=round(sum(durations) / 1000, 1), speed=a.speed,
                stride=a.stride, scale=a.scale,
                resolution_mix=summary['resolution_mix'],
                resolution_changes=sum(r0['resolution'] != r1['resolution'] for r0, r1 in zip(rows, rows[1:])),
                mean_service_ms=round(summary['service_ms']['mean'], 1), budget_ms=run['arguments']['budget_ms'],
                budget_miss_fraction=summary['budget_miss_fraction'], displayed_confidence=a.confidence,
                pair_skew_ms=manifest['pair_skew_ms'], affine=manifest.get('affine'),
                protocol='Offline TensorRT replay on the Jetson AGX Orin of every saved RGB frame of the clip, paired with '
                         'the nearest thermal frame after a clock-offset estimate and aligned with a background-estimated '
                         'affine. Native image display, not simulated lower-resolution imagery.',
                note=a.note, theme=a.theme, text_color=a.text_color, footnote=not a.no_footnote, badge=not a.no_badge, metrics=not a.no_metrics, title=not a.no_title, selection='Whole clip; unlabeled, so this illustrates controller behavior, not accuracy.')
    a.output.with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(dict(output=str(a.output), bytes=a.output.stat().st_size, **meta), indent=2))


if __name__ == '__main__':
    main()
