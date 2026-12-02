"""Package a read-only calibration inventory and generate navigable summaries.

Reads an existing audit; never opens a camera or changes source calibration data.
The authored interpretation lives in docs/calibration/audits/20260925/*.md.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import shutil

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(cell(v) for v in row) + " |" for row in rows),
    ])


def link(path, label=None):
    return f"[{label or str(path)}](<{str(path).replace(chr(92), '/')}>)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    src, out = args.source, args.output
    out.mkdir(parents=True, exist_ok=True)
    inv, evidence = out / "inventory", out / "evidence"
    inv.mkdir(exist_ok=True)
    evidence.mkdir(exist_ok=True)
    for f in (src / "local").iterdir():
        if f.suffix in {".json", ".csv"}:
            shutil.copy2(f, inv / f.name)
    for f in src.iterdir():
        if f.is_file() and f.suffix in {".json", ".md", ".py"}:
            shutil.copy2(f, evidence / f.name)

    scope = read(inv / "scope.json")
    dirs = read(inv / "directories.json")
    assets = read(inv / "assets.json")
    checks = read(inv / "checks.json")
    configs = read(inv / "configured_datasets.json")
    legacy = read(evidence / "legacy_dataset_semantics.json")
    ubuntu = read(evidence / "ubuntu_inventory.json")
    ld = {x["dataset"]: x for x in legacy["datasets"]}
    dir_by_root = collections.defaultdict(list)
    assets_by_root = collections.defaultdict(list)
    for row in dirs:
        dir_by_root[row["root"]].append(row)
    for row in assets:
        assets_by_root[row["root"]].append(row)

    rows = []
    for root in scope["roots"]:
        p = Path(root["root"])
        rr, aa = dir_by_root[str(p)], assets_by_root[str(p)]
        sem = ld.get(p.name, {})
        if sem:
            meaning = sem["pairing"] + "；" + sem["scan_semantics"]
        elif p.name == "fat":
            meaning = "补充发现范围；492660文件不计作标定采集；物理采集身份未确认"
        elif root["kind"] == "capture_or_dataset":
            meaning = "未完成逐样本来源/光学状态判定"
            if p.name.startswith("LF_ToF"):
                meaning = "LF–ToF导入数据支线；不并入SL参考"
            elif p.name == "20251203" or p.name == "white_compare":
                meaning = "White/前端比较支线；不能单独提供公制深度"
        else:
            meaning = "代码/实验/部署副本；不计作独立采集"
        found = []
        if any("K" in a for a in aa): found.append("K数值")
        if any("T" in a for a in aa): found.append("T数值")
        if any("a" in a and "c" in a for a in aa): found.append("a,c数值")
        if any("field_calibration" in a["name"] for a in aa): found.append("field")
        if any("slope" in a["name"] for a in aa): found.append("slope")
        if any("centers" in a["name"] for a in aa): found.append("MLA")
        rows.append([link(p), root["kind"], root.get("files", 0), root.get("assets", 0),
                     root.get("mpdat", 0), root.get("candidate_raw_pair_directories", 0),
                     sum(x["prefield_candidates"] for x in rr),
                     "/".join(found) or "未识别", meaning])
    content = """# 全范围目录账本

采集于2026-09-25至26。返回 [总览](README.md)。机器明细在 [inventory](inventory/root_inventory.csv)。

这是一张**范围账本**：一行是扫描根，不是一场实验、一个光学配置或独立姿态。同日D盘衍生数据和E盘原始数据分别列出，不重复计为两场实验；同名不证明逐帧同步。没有识别到K/SL不等于从未有过。

`资产候选`包括全部MAT和按名称识别的前端/coef/field/配置文件，可能含研究副本和合成测试。`数字TIF`仅按文件名识别，须看directories.json中的header确认是否LF stack。`共置目录`仅证明BMP/AVI与MPDAT位于同目录，不证明时序同步。

物理镜头、对焦、光圈、传感器身份不能从日期或K像素值反推；当前配置与更深入旧数据语义见 [前端证据](evidence/frontend_evidence.md)、[旧数据语义](evidence/legacy_dataset_semantics.md)。

## 本地全部扫描根

""" + table(["根目录", "范围类型", "文件副本数", "资产候选", "MPDAT", "原始共置目录", "数字TIF", "参数证据", "解释与缺口"], rows)
    content += "\n\n## Ubuntu采集与分析容器\n\n原始PNG数来自7000×9344头信息；空初始化、派生结果容器与真实采集分开。路径均位于SSH Ubuntu。详见 [Ubuntu研究账本](evidence/ubuntu_evidence.md)。\n\n"
    content += table(["会话", "原始LF PNG", "板格距mm", "用途", "SL配对"], [
        [s["session_id"], s["raw_full_sensor_png_count"], s.get("curated_annotation", {}).get("board_mm", "未知"),
         s.get("curated_annotation", {}).get("role", s.get("purpose", "未知")), "会话内无MPDAT；外部配对未知"]
        for s in ubuntu["sessions"]])
    content += "\n\n## 未深入的范围\n\n"
    content += table(["目录", "原因"], [[link(x["path"]), x["reason"]] for x in scope["excluded_roots"]])
    content += "\n\n自动扫描跳过目录名：`" + "`, `".join(scope["pruned_directory_names"]) + "`。没有遍历全机所有盘符/云端。Ubuntu另保留617个其他会话的名称/用途索引，未把机器人与D435研究纳入LF标定数量。A1002/A1003训练副本与Fit1未全盘展开；此前已知上传副本不作为新增采集。\n"
    if (evidence / "p16_evidence.md").exists():
        content += "\nP16近期采集与0806工作目录另见 [P16账本](evidence/p16_evidence.md)，不能按同名认定本地scratch与远端完全相同。\n"
    if (out / 'hdrive_supplement_20260930.md').exists():
        content += '\n\n09/30新增H盘范围和当前家族解释见[H盘补充](hdrive_supplement_20260930.md)及[家族登记](family_register.md)；本页仍为原扫描范围快照，不合并副本数量。\n'
    (out / "catalogue.md").write_text(content + "\n", encoding="utf-8")

    sets = checks["configured_sets"]
    config_rows = []
    for name in dict.fromkeys(s["dataset"] for s in sets):
        ss = [s for s in sets if s["dataset"] == name]
        cb = sum(s["stacks"] for s in ss if s["kind"] == "checkerboard_sets")
        config_rows.append([name, cb, sum(s["stacks"] for s in ss)-cb,
                            sum(len(s["missing_source_directory"]) for s in ss),
                            sum(len(s["missing_mpdat"]) for s in ss),
                            sum(len(s["missing_z"]) for s in ss),
                            sum(len(s["stale_z"]) for s in ss),
                            "; ".join(sorted({sh for s in ss for sh in s["stack_header_shapes"]}))])
    field_rows = []
    for f in checks["field_checks"]:
        hist = np.array(f["spatial_depth_4x3x5_counts"])
        field_rows.append([f["dataset"], f'{f["accepted_stacks"]}/{f["source_stacks"]}',
                           f'{f["valid_depth_corners"]}/{f["source_corners"]}',
                           f'{f["depth_bin_edges_mm"][0]:.1f}–{f["depth_bin_edges_mm"][-1]:.1f}',
                           f'{np.count_nonzero(hist.sum(2))}/12', f'{f["spatial_depth_occupied"]}/60',
                           f["normalization_matches_stored"], f["exported_coef_is_negative_internal"]])
    content = """# 本轮离线检查结果

返回 [总览](README.md)。检查只读取头信息、配置、小MAT数值和已存角点，不做重新拟合、推理、采集或投影。

## 当前7份配置

620是配置解析出的public数字TIF文件数，含棋盘、点阵、实景、PSF，不是620个标定姿态。缺原始目录与缺MPDAT分开：前者原目录不存在，后者目录存在却找不到MPDAT。

""" + table(["批次", "棋盘TIF", "其他TIF", "原目录缺失", "目录内缺MPDAT", "缺Z投影", "Z时间戳旧", "stack头shape"], config_rows)
    content += """

134份Z未通过新鲜度检查，82份缺失。0319/0604部分投影并非当前配置要求生成；缺失表示该比较不可直接执行，不自动认定流水线出错。1031的120条原始路径指向旧F盘，当前不可解析；E盘同日仅有少量文件，不能凭日期批量改路径。1222 pointboard/00033原始MPDAT缺失，属于已知排除。

时间戳旧的定义：Z早于对应prefield stack或当前center_calib_assets/iniCamPose.mat。复制/恢复也会改变时点；这里只判定不能保证版本配套，未证明Z数值一定错误。没有自动重投影。

620份LF stack及已有Z的头读取/空间尺寸匹配未报错。500份配置对应BMP通过头部和文件长度检查；**未完整解码，不排除像素损坏**，例如此前登记的0526_2/real/00023问题不能据此解除。0319实际输出为81×407×609，与配置768×1024不符。

44个非pytest资产读取到K；有限值、正焦距、可用T的旋转正交性与P=KT检查未发现异常；32个pytest合成资产单列。相同K/正常矩阵不证明真实相机精度。

## 配置声明的光学与采样组合

下面的焦距/像元/格距是配置值，不是本次实物计量；尤其不能用于给其他未知批次补值。0604明确借0526_2前端，1031借1222前端和K；其他日期关系不能照此类推。

"""
    family_rows = []
    for item in configs:
        cfg = item['config']; cb = cfg['checkerboard']; pre = cfg['preprocess']
        family_rows.append([cfg['dataset_name'], cb.get('square_size', '未知'),
                            round(cb['center_focal_m']*1000,3) if 'center_focal_m' in cb else '未知',
                            round(cb['pixel_size_m']*1e6,3) if 'pixel_size_m' in cb else '未知',
                            f"{pre.get('crop_h')}×{pre.get('crop_w')}",
                            f"{pre.get('flip_h')}/{pre.get('flip_w')}",
                            cfg['paths'].get('raw_calib',{}).get('asset_dir',cfg['paths'].get('raw_calib',{}).get('sum_dir','未知'))])
    content += table(['批次','板格距mm','声明焦距mm','声明像元µm','配置裁剪H×W','flip H/W','White/前端来源'],family_rows)
    content += """

## 已存场标定数据的共同检查

""" + table(["批次", "接受/输入stack", "有效正深度/总角点", "存储深度范围mm", "空间占用", "空间×深度占用", "视差公式一致", "导出coef符号一致"], field_rows)
    content += """

5份资产均找到全81页中的中心MATLAB页41（Python页40），视图索引符合记录的vu顺序，中心field为零，b=0。内部normalized observed shift使用`dot(target-center, angular_offset)/||angular_offset||²`；导出runtime a,c为内部a,c的负号。两种符号定义一致，不是参数冲突。

占用图只统计已被接受且深度为正的角点，在输出全视场粗分4×3格，每批按自身深度范围等宽分5层。不同批次深度层不相同；占满也不保证姿态多样或估计稳定。0526_2有24/2816角点没有有限正深度。0526仅18/60空间深度格有支持，不能把文件中的整幅field当成全场实测证据。

![各批次空间与深度支持](coverage.png)

图上第一行是各区域角点数；第二行按近到远显示每个区域的5层支持。颜色按各面板独立的log(1+n)显示，以数字为准，跨面板不要比较颜色。

## 逐条机器结果与复查

- [checks.json](inventory/checks.json)：矩阵、各set、field公式/覆盖检查。
- [configured_samples.csv](inventory/configured_samples.csv)：620条样本路径、MPDAT/raw映射、投影与interp可用性。
- [configured_set_checks.csv](inventory/configured_set_checks.csv)：各集合的缺失与过期样本ID。
- [assets.json](inventory/assets.json)：参数数组头、数值摘要、深度与空间范围。

运行命令见总览。检查通过只适用于所声明的检查层级，不能升级为全部历史数据精度已验证。
"""
    if (out / 'hdrive_supplement_20260930.md').exists():
        content += '\n\n09/30补充：旧F配置的120组输入已在H盘找到对应目录并有8组中心图核对；当前配置未改。请区分配置路径失效与源数据实际存在，见[H盘补充](hdrive_supplement_20260930.md)。\n'
    (out / "checks.md").write_text(content, encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(checks["field_checks"]), figsize=(17, 6.5), constrained_layout=True)
    for col, f in enumerate(checks["field_checks"]):
        hist = np.array(f["spatial_depth_4x3x5_counts"])
        spatial = hist.sum(2).T
        joint = hist.transpose(2, 1, 0).reshape(5, 12)
        for ax, data in [(axes[0,col], spatial), (axes[1,col], joint)]:
            ax.imshow(np.log1p(data), cmap="YlGnBu", aspect="auto", vmin=0)
            for (y,x), n in np.ndenumerate(data):
                ax.text(x, y, str(n), ha="center", va="center", fontsize=8 if data.shape[1]==4 else 5.5,
                        color="white" if np.log1p(n)>np.log1p(data.max())*.6 else "#444")
        axes[0,col].set_title(f'{f["dataset"]}\n{int(np.count_nonzero(spatial))}/12 spatial cells')
        axes[0,col].set_xticks(range(4), ["left", "", "", "right"])
        axes[0,col].set_yticks(range(3), ["top", "", "bottom"])
        edges = f["depth_bin_edges_mm"]
        axes[1,col].set_yticks(range(5), [f'{edges[i]:.0f}–{edges[i+1]:.0f}' for i in range(5)])
        axes[1,col].set_xticks(range(12), [str(i+1) for i in range(12)])
        axes[1,col].set_xlabel("FOV cell (row-major)")
        axes[1,col].set_title(f'{f["spatial_depth_occupied"]}/60 joint cells', fontsize=10)
    axes[1,0].set_ylabel("Depth interval (mm)")
    fig.suptitle("Support of stored accepted calibration corners — occupancy, not accuracy", fontsize=15)
    fig.savefig(out / "coverage.png", dpi=170)
    plt.close(fig)
    print(json.dumps({"output":str(out),"roots":len(scope["roots"]),"assets":len(assets),"configured_samples":sum(s["stacks"] for s in sets),"ubuntu_sessions":len(ubuntu["sessions"])}))


if __name__ == "__main__":
    main()
