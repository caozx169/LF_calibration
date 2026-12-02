"""Bounded read-only member audit of archives discovered by E34.

No extraction, no execution, no whole-archive equality assertion. A few exact
member comparisons establish only the explicitly named archive/directory links.
"""

from __future__ import annotations

from configs.contracts import RUNS_ROOT

import json
import subprocess
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[2]
OUT = RUNS_ROOT / 'calibration/20261009_historical_synthesis'
INPUT = RUNS_ROOT / 'calibration/20261009_unclassified_reconciliation/new_top_level_entries.json'


def zip_header(path: Path):
    row = {"path": str(path), "bytes": path.stat().st_size, "format": "zip"}
    with zipfile.ZipFile(path) as archive:
        files = [info for info in archive.infolist() if not info.is_dir()]
        suffixes = Counter(PurePosixPath(info.filename).suffix.lower() for info in files)
        row.update(member_files=len(files), uncompressed_bytes=sum(i.file_size for i in files),
                   extensions=dict(suffixes.most_common(12)),
                   first_members=[i.filename for i in files[:6]],
                   image_members=sum(n for s, n in suffixes.items()
                                     if s in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}),
                   geometry_members=sum(n for s, n in suffixes.items()
                                        if s in {".mpdat", ".pcd", ".ply", ".exr", ".pfm"}))
        names = set(i.filename.lower() for i in files)
        row["calibration_named_members"] = sum(
            any(t in name for t in ["calib", "checker", "checkboard", "white", "intrinsic"])
            for name in names)
        comparisons = []
        for info in files:
            if len(comparisons) >= 3:
                break
            if info.file_size > 2 * 1024 * 1024 or info.flag_bits & 1:
                continue
            parts = PurePosixPath(info.filename.replace("\\", "/")).parts
            if not parts or any(p in {"..", "/"} or ":" in p for p in parts):
                continue
            # Candidate paths are still explicitly recorded; equality is content-based.
            candidates = [path.parent.joinpath(*parts), path.with_suffix("").joinpath(*parts)]
            if len(parts) > 1:
                candidates.append(path.with_suffix("").joinpath(*parts[1:]))
            candidates = list(dict.fromkeys(p for p in candidates if p.is_file()))
            for candidate in candidates[:1]:
                if candidate.stat().st_size != info.file_size:
                    comparisons.append({"member": info.filename, "local": str(candidate),
                                        "equal": False, "reason": "size differs"})
                else:
                    comparisons.append({"member": info.filename, "local": str(candidate),
                                        "equal": archive.read(info) == candidate.read_bytes(),
                                        "compared_bytes": info.file_size})
        row["bounded_member_comparisons"] = comparisons
        row["archive_directory_identity_established"] = False
    return row


def seven_zip_header(path: Path):
    command = Path("C:/Program Files/7-Zip/7z.exe")
    row = {"path": str(path), "bytes": path.stat().st_size, "format": "7z"}
    if not command.exists():
        return dict(row, status="listing_tool_not_available; archive not extracted")
    result = subprocess.run([str(command), "l", "-slt", str(path)], capture_output=True,
                            timeout=45, encoding="utf-8", errors="replace")
    paths = [line[7:] for line in result.stdout.splitlines() if line.startswith("Path = ")]
    sizes = [int(line[7:]) for line in result.stdout.splitlines()
             if line.startswith("Size = ") and line[7:].isdigit()]
    return dict(row, status="listed" if result.returncode == 0 else "listing_failed",
                returncode=result.returncode, member_path_count=max(0, len(paths)-1),
                first_members=paths[1:7], member_uncompressed_bytes=sum(sizes),
                diagnostic=result.stderr.strip()[:1500] if result.returncode else "",
                archive_directory_identity_established=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    entries = json.loads(INPUT.read_text(encoding="utf-8"))
    results = []
    for entry in entries:
        path = Path(entry["root"])
        if entry["kind"] != "file" or path.suffix.lower() not in {".zip", ".7z"}:
            continue
        try:
            row = zip_header(path) if path.suffix.lower() == ".zip" else seven_zip_header(path)
            row.setdefault("status", "listed")
        except Exception as exc:
            row = {"path": str(path), "status": "unreadable", "error": repr(exc)}
        results.append(row)
        print(path.name, row["status"], row.get("member_files", row.get("member_path_count")), flush=True)
        (OUT / "archive_headers.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    lines = ["# 新顶层归档的有界只读检查", "", "2026-10-09。只读中央目录/归档头，不解压、不执行。"
             "小成员逐值比较只支持列明成员的关系，不能证明整个归档是目录副本。", "",
             "| 归档 | 状态 | 成员数 | 有界同值成员/比较成员 |", "|---|---|---:|---:|"]
    for row in results:
        checks = row.get("bounded_member_comparisons", [])
        count = row.get("member_files", row.get("member_path_count", ""))
        lines.append(f"| {Path(row['path']).name} | {row['status']} | {count} | "
                     f"{sum(c['equal'] for c in checks)}/{len(checks)} |")
    lines.extend(["", "完整成员类型、首个路径示例与逐项比较在archive_headers.json。"
                  "归档里的同名日期、calib文件名或同字节示例均不自动绑定设备/板/焦点身份。", ""])
    (OUT / "archive_headers.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
