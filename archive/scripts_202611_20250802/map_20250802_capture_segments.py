"""Recover Pic-counter order and visual context without altering raw data."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("E:/rawdata/20250802"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frames, groups = [], []
    for directory in sorted(p for p in args.raw_root.iterdir() if p.is_dir()):
        own = []
        for bmp in directory.rglob("*.bmp"):
            match = re.fullmatch(r"Pic_(\d+)", bmp.stem)
            if match is None:
                raise ValueError(f"Unrecognized frame identity: {bmp}")
            files = list(bmp.parent.glob("*.mpdat"))
            own.append(dict(group=directory.name, pic_index=int(match[1]), sample_directory=bmp.parent.name,
                            bmp=str(bmp), bmp_bytes=bmp.stat().st_size,
                            bmp_mtime_ns=bmp.stat().st_mtime_ns,
                            mpdat=str(files[0]) if len(files)==1 else None,
                            mpdat_count_in_directory=len(files)))
        own.sort(key=lambda f: f["pic_index"])
        if not own:
            continue
        frames.extend(own)
        ids = [f["pic_index"] for f in own]
        groups.append(dict(group=directory.name, bmp_count=len(own), mpdat_count=len(list(directory.rglob("*.mpdat"))),
                           pic_first=min(ids), pic_last=max(ids),
                           missing_within_range=sorted(set(range(min(ids),max(ids)+1))-set(ids))))
        montage = Image.new("RGB", (990, 275), "white")
        draw = ImageDraw.Draw(montage)
        draw.text((8, 5), f"{directory.name}: Pic {min(ids)}-{max(ids)}; {len(own)} BMP", fill="black")
        samples = []
        for col, index in enumerate(sorted({0,len(own)//2,len(own)-1})):
            frame = own[index]
            raw = cv2.imread(frame["bmp"], cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise ValueError(f"Cannot read BMP: {frame['bmp']}")
            preview = cv2.resize(raw, (1035,775), interpolation=cv2.INTER_AREA).astype(np.float32)
            lo, hi = np.percentile(preview,[.5,99.5])
            preview = np.rint(np.clip((preview-lo)/max(hi-lo,1e-6),0,1)**(1/2.2)*255).astype(np.uint8)
            # Same display transform for every original BMP. Do not borrow the
            # inconsistent flips from old processed stacks.
            preview = np.ascontiguousarray(preview[::-1])
            tile = Image.fromarray(preview).resize((330,247))
            montage.paste(tile,(330*col,28))
            draw.text((330*col+8,15),f"Pic_{frame['pic_index']} / raw {frame['sample_directory']}",fill="black")
            samples.append({k: frame[k] for k in ("pic_index","sample_directory","bmp")})
        montage.save(output/f"{directory.name}_first_middle_last.jpg",quality=92)
        groups[-1]["preview_samples"] = samples
        print(json.dumps(dict(group=directory.name,frames=len(own),pic_range=[min(ids),max(ids)])),flush=True)
    frames.sort(key=lambda f:f["pic_index"])
    groups.sort(key=lambda g:g["pic_first"])
    ids=[f["pic_index"] for f in frames]
    if len(ids)!=len(set(ids)):
        raise ValueError("Pic counter repeats across source groups")
    spans=[]
    for f in frames:
        if not spans or spans[-1]["group"]!=f["group"]:
            spans.append(dict(group=f["group"],first=f["pic_index"],last=f["pic_index"],frames=1))
        else:
            spans[-1]["last"]=f["pic_index"]
            spans[-1]["frames"]+=1
    gaps=sorted(set(range(min(ids),max(ids)+1))-set(ids))
    result=dict(operation="Read-only raw inventory, original Pic counter timeline, raw BMP representative previews; no calibration or extraction",raw_root=str(args.raw_root),
                sequence_boundary="Pic counter is a source sequence indicator; mtime is not used as exposure time. A missing number does not prove a missing calibration frame.",
                preview_method="Native LF BMP area downsample to 1035x775; percentile display scaling and gamma; common vertical display flip for every source. These are raw-scene previews, not calibrated subview extractions.",
                bmp_total=len(frames),unique_pic_ids=len(set(ids)),global_missing_pic_ids=gaps,
                groups=groups,source_order_segments=spans)
    (output/"timeline.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    with (output/"raw_frame_inventory.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,list(frames[0]));writer.writeheader();writer.writerows(frames)
    chunks=[['checkboard_pose1','continue_pose1','continue_pose2','checkboard_pose2'],
            ['checkboard_pose3','mtf_pose3','continue_pose3'],
            ['continue_pose4','continue_pose5','checkboard_pose6','continue_pose6'],
            ['checkboard_pose7','continue_pose7','continue_pose8','continue']]
    for index,names in enumerate(chunks,1):
        canvas=Image.new("RGB",(990,275*len(names)),"white")
        for row,name in enumerate(names):
            canvas.paste(Image.open(output/f"{name}_first_middle_last.jpg"),(0,row*275))
        canvas.save(output/f"sequence_context_{index}.jpg",quality=92)
    print(json.dumps(dict(status="COMPLETE",bmp_total=len(frames),groups=len(groups),missing_ids=len(gaps))),flush=True)


if __name__=="__main__":
    main()
