"""Make one screening video per named RAW capture session, without changing sources.

conda run -n soap python scripts/tools/render_raw_capture_videos.py
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import html
import json
from pathlib import Path
import re
import struct
import subprocess
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SESSIONS = [
    ("20250529_foton_targets", "05月29日 · 福田靶标与现场", "E:/rawdata/20250529"),
    ("20250529_foton_01", "05月29日 · 福田连续采集 1", "E:/rawdata/20250529_01"),
    ("20250529_foton_02", "05月29日 · 福田连续采集 2", "E:/rawdata/20250529_02"),
    ("20250529_foton_03", "05月29日 · 福田现场 3", "E:/rawdata/20250529_03"),
    ("20251021_foton_real", "10月21日 · 福田园区", "H:/20251021/real"),
    ("20251024_tsinghua_road1", "10月24日 · 清华道路 1", "H:/20251024/road1"),
    ("20251024_tsinghua_road2", "10月24日 · 清华道路 2", "H:/20251024/road2"),
    ("20251024_tsinghua_road3", "10月24日 · 清华道路 3", "H:/20251024/road3"),
]


def inventory(root, timestamp_source="filename", excluded=None):
    records = []
    for path in root.rglob("*.bmp"):
        if timestamp_source == "parent":
            match = re.fullmatch(r"(\d{4})_(\d{1,2})_(\d{1,2})_(\d{1,2})_(\d{1,2})_(\d{1,2})", path.parent.name)
            if not match and path.parent == root:
                if excluded is not None:
                    excluded.append(dict(source_bmp=str(path), reason="loose image without capture timestamp", bytes=path.stat().st_size))
                continue
            if not match:
                raise ValueError(f"Capture directory timestamp missing: {path}")
            stamp = datetime(*(int(value) for value in match.groups()))
        else:
            match = re.fullmatch(r"Pic_(\d{17})-\d+\.bmp", path.name, flags=re.I)
            if not match:
                raise ValueError(f"Capture timestamp missing: {path}")
            stamp = datetime.strptime(match[1], "%Y%m%d%H%M%S%f")
        records.append((stamp, path))
    records.sort(key=lambda row: (row[0], str(row[1])))
    if not records:
        raise ValueError(f"No BMP in {root}")
    return records


def preview(path, scale):
    # Read this acquisition's uncompressed grayscale BMP directly. Avoid the
    # full-resolution decoded copy, and scan mapped rows on one CPU thread so
    # the mechanical source drive can read sequentially. Verified pixel-exact
    # against OpenCV decoding plus INTER_AREA on the same inputs.
    with path.open("rb") as stream:
        header = stream.read(1078)
    if header[:2] != b"BM":
        raise ValueError(f"Expected BMP: {path}")
    offset = struct.unpack_from("<I", header, 10)[0]
    dib_size = struct.unpack_from("<I", header, 14)[0]
    width, signed_height = struct.unpack_from("<ii", header, 18)
    bits = struct.unpack_from("<H", header, 28)[0]
    compression = struct.unpack_from("<I", header, 30)[0]
    palette = np.frombuffer(header[54:1078], np.uint8).reshape(-1, 4)
    if (dib_size != 40 or bits != 8 or compression != 0 or width <= 0
            or offset != 1078 or palette.shape != (256, 4)
            or not np.array_equal(palette[:, :3], np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1))):
        raise ValueError(f"Expected uncompressed 8-bit BMP with linear gray palette: {path}")
    height = abs(signed_height)
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=offset,
                    shape=(height, (width + 3) // 4 * 4))
    # Keep only complete blocks. Center-crop 5 columns/3 rows at either edge
    # for the current 9344x7000 input, then average every 13x13 block.
    crop_width, crop_height = width // scale * scale, height // scale * scale
    x, y = (width - crop_width) // 2, (height - crop_height) // 2
    small = cv2.resize(raw[y:y + crop_height, x:x + crop_width],
                       (crop_width // scale, crop_height // scale), interpolation=cv2.INTER_AREA)
    # Match the vertical image-axis flip in the existing extraction pipeline;
    # the angular-axis flip there does not apply to a spatially averaged image.
    if signed_height < 0:
        small = cv2.flip(small, 0)
    return small, dict(source_width=width, source_height=height,
                      source_dtype="uint8", crop_xywh=[x, y, crop_width, crop_height])


def annotate(frame, stamp):
    frame = frame.copy()
    text = stamp.strftime("%Y-%m-%d %H:%M:%S.") + f"{stamp.microsecond // 1000:03d}"
    cv2.rectangle(frame, (8, 8), (334, 32), 0, -1)
    cv2.putText(frame, text, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, .52, 235, 1, cv2.LINE_AA)
    return frame


def gallery(output, entries, fps, scale):
    cards = []
    for row in entries:
        duration = row["frames"] / fps
        cards.append(f'''<article id="{row['id']}"><h2>{html.escape(row['title'])}</h2>
<p>{row['frames']:,} 帧 · {int(duration // 60)}分{round(duration % 60):02}秒 · {row['first_time'][11:19]}—{row['last_time'][11:19]}</p>
<video controls preload="none" playsinline poster="{row['id']}_poster.jpg" src="{row['id']}.mp4"></video>
<div class="row"><label>速度 <select onchange="this.closest('article').querySelector('video').playbackRate=Number(this.value)"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select></label>
<a href="{row['id']}.mp4" download>下载视频</a></div>
<label class="mark">筛选笔记 <textarea data-key="{row['id']}" placeholder="例如：01:20—01:35 有行人与车交错，可做 demo"></textarea></label></article>''')
    document = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>道路采集 · 素材预览</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#101214;color:#edf0f2;font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:1450px;margin:auto;padding:32px 24px}}h1{{font-size:29px;margin:0 0 8px}}.intro{{color:#b7bfc7;max-width:900px;margin:0 0 24px}}.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}}article{{padding:20px;background:#1c2024;border:1px solid #30363d;border-radius:12px}}h2{{font-size:20px;margin:0 0 4px}}article p{{margin:0 0 12px;color:#b7bfc7}}video{{display:block;width:100%;background:#000;border-radius:6px}}.row{{display:flex;justify-content:space-between;align-items:center;margin:14px 0}}a{{color:#a8d3ff}}select,button,textarea{{font:inherit;background:#111418;color:#edf0f2;border:1px solid #49535d;border-radius:6px;padding:6px 10px}}textarea{{display:block;width:100%;height:70px;resize:vertical;margin-top:6px}}.mark{{display:block;color:#c3cbd3}}header{{display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:8px}}button{{cursor:pointer}}@media(max-width:850px){{.grid{{grid-template-columns:1fr}}main{{padding:20px 12px}}header{{display:block}}}}
</style><main><header><h1>道路采集 · 素材预览</h1><button id="export">导出筛选笔记</button></header>
<p class="intro">每段采集一个视频。宽高各降采样 {scale} 倍，原始灰度与亮度，{fps:g} fps；组间等待直接跳过。画面时间来自原始文件名或采集目录。笔记保存在当前浏览器，可导出。</p>
<div class="grid">{''.join(cards)}</div></main><script>
const prefix='raw13_screening_20261113_';
for(const box of document.querySelectorAll('textarea')){{try{{box.value=localStorage.getItem(prefix+box.dataset.key)||'';}}catch{{}}box.addEventListener('input',()=>{{try{{localStorage.setItem(prefix+box.dataset.key,box.value);}}catch{{}}}});}}
document.querySelectorAll('video').forEach(v=>v.addEventListener('play',()=>document.querySelectorAll('video').forEach(other=>{{if(other!==v)other.pause();}})));
document.querySelector('#export').onclick=()=>{{const notes=[...document.querySelectorAll('article')].map(a=>({{clip:a.id,title:a.querySelector('h2').textContent,note:a.querySelector('textarea').value}}));const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([JSON.stringify(notes,null,2)],{{type:'application/json'}}));link.download='筛选笔记.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);}};
</script></html>'''
    (output / "index.html").write_text(document, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/calibration/20261113_raw13_video_preview"))
    parser.add_argument("--fps", type=float, default=5)
    parser.add_argument("--scale", type=int, default=13)
    parser.add_argument("--samples-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Keep matching completed videos; restart only incomplete outputs")
    parser.add_argument("--sessions-file", type=Path, help="JSON list of {id, title, root} for an explicit subset or remote session")
    parser.add_argument("--timestamp-source", choices=("filename", "parent"), default="filename")
    parser.add_argument("--ffmpeg", type=Path, help="Existing FFmpeg executable; otherwise use imageio_ffmpeg")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if args.ffmpeg:
        ffmpeg = str(args.ffmpeg.resolve())
    else:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    sessions = SESSIONS
    if args.sessions_file:
        sessions = [(row["id"], row["title"], row["root"]) for row in json.loads(args.sessions_file.read_text(encoding="utf-8"))]
    entries = []
    manifest_path = output / "manifest.json"
    completed = {row["id"]: row for row in json.loads(manifest_path.read_text(encoding="utf-8"))["sessions"]} if args.resume and manifest_path.exists() else {}
    sheet = Image.new("RGB", (1440, ((len(sessions) + 1) // 2) * 610), "#ededed")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 23)
    for index, (ident, title, source) in enumerate(sessions):
        excluded = []
        records = inventory(Path(source), args.timestamp_source, excluded)
        middle_stamp, middle_path = records[len(records) // 2]
        middle, source_info = preview(middle_path, args.scale)
        height, width = middle.shape
        if width % 2 or height % 2:
            raise ValueError("H264 yuv420p output requires even dimensions")
        poster = annotate(middle, middle_stamp)
        cv2.imwrite(str(output / f"{ident}_poster.jpg"), poster)
        x, y = index % 2 * 720, index // 2 * 610
        sheet.paste(Image.fromarray(poster).convert("RGB"), (x, y + 55))
        draw.text((x + 10, y + 10), title, fill="black", font=font)
        row = dict(id=ident, title=title, root=source, frames=len(records), fps=args.fps,
                   duration_seconds=len(records) / args.fps, width=width, height=height,
                   first_time=records[0][0].isoformat(timespec="milliseconds"),
                   last_time=records[-1][0].isoformat(timespec="milliseconds"), **source_info)
        if args.timestamp_source != "filename":
            row["timestamp_source"] = args.timestamp_source
        if excluded:
            row["excluded_files"] = excluded
        if not args.samples_only:
            final_path = output / f"{ident}.mp4"
            partial = output / f"{ident}.partial.mp4"
            if final_path.exists():
                old = completed.get(ident)
                if not args.resume or not old or any(old.get(k) != v for k, v in row.items()):
                    raise FileExistsError(f"Existing output has no matching manifest: {final_path}")
                entries.append(old)
                print(f"KEEP {ident}: matching completed video", flush=True)
                continue
            if partial.exists() and args.resume:
                partial.rename(output / f"{ident}.interrupted_{datetime.now():%H%M%S}.mp4")
            command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "gray",
                       "-s:v", f"{width}x{height}", "-r", str(args.fps), "-i", "pipe:0", "-an",
                       "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-threads", "2",
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)]
            started = time.monotonic()
            next_progress = started
            with (output / f"{ident}_encode.log").open("wb") as log:
                proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
                try:
                    with (output / f"{ident}_frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["frame_zero_based", "video_seconds", "capture_time", "gap_from_previous_seconds", "source_bmp"])
                        previous = None
                        for frame_index, (stamp, path) in enumerate(records):
                            frame, info = preview(path, args.scale)
                            if info != source_info or frame.shape != (height, width):
                                raise ValueError(f"Input geometry changed: {path}")
                            proc.stdin.write(annotate(frame, stamp).tobytes())
                            writer.writerow([frame_index, frame_index / args.fps, stamp.isoformat(timespec="milliseconds"),
                                             (stamp - previous).total_seconds() if previous else "", str(path)])
                            previous = stamp
                            if time.monotonic() >= next_progress:
                                elapsed = time.monotonic() - started
                                print(f"{ident}: {frame_index + 1}/{len(records)} frames, {elapsed:.1f}s", flush=True)
                                next_progress = time.monotonic() + 25
                    proc.stdin.close()
                    if proc.wait() != 0:
                        raise RuntimeError(f"FFmpeg failed; see {ident}_encode.log")
                except BaseException:
                    if proc.poll() is None:
                        proc.terminate()
                    proc.wait()
                    raise
            partial.rename(final_path)
            row["video_bytes"] = final_path.stat().st_size
            print(f"DONE {ident}: {len(records)} frames, {row['duration_seconds']:.1f}s video, {time.monotonic() - started:.1f}s processing", flush=True)
        entries.append(row)
        (output / "manifest.json").write_text(json.dumps(dict(
            scale=args.scale, fps=args.fps, orientation="vertical flip (same spatial orientation as legacy extraction)",
            downsampling="13x13 block average after centered crop to complete blocks", brightness="native uint8, no gain/gamma/normalization",
            timing="all BMP in filename timestamp order; fixed fps, acquisition gaps removed", sessions=entries), ensure_ascii=False, indent=2), encoding="utf-8")
        gallery(output, entries, args.fps, args.scale)
    sheet.save(output / "contact_sheet.jpg", quality=92)
    print(f"Gallery: {output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
