# -*- coding: utf-8 -*-
"""Build the machine-readable qualification inventory (Package A of next_experiments.md).

Reads only existing evidence produced by the 2026-09-30 all-SL experiment round and
emits a per-asset stratification: comparable / conditional / excluded / unknown.
No source data, production calibration, or historical parameter is modified.
Judgement (stratum, reasons, conditions) lives in the ANNOTATIONS tables below with
evidence references; every numeric value is copied mechanically from evidence files.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import re
from collections import defaultdict

import pandas as pd

STRATA = ("comparable", "conditional", "excluded", "unknown")

STRATA_DEFINITIONS = {
    "comparable": "身份、配对、名义尺度一致性均未发现冲突,可进入受控对照;不等于认证真值或精度排名",
    "conditional": "可使用但附有明确条件(残差需先分解/仅诊断协议/副本需同留出组/名义未独立确认等)",
    "excluded": "不进入普通精度比较(名义尺度冲突、场景错配、非棋盘、观测异常、非独立副本),保留为诊断资产",
    "unknown": "身份、名义、映射或覆盖未建立;无独立证据前保持未知,不用SL数值回填",
}

# ---------------------------------------------------------------------------
# Curated annotation layer. Each entry: stratum, reasons, conditions,
# upgrade, evidence (repo-relative doc paths or evidence files).
# ---------------------------------------------------------------------------

BATCH_ANNOTATIONS = {
    "20251222": dict(stratum="comparable",
        reasons=["用户确认硬板与硬件主线;44帧全部配对;名义25与SL测25.082一致(0.33%)",
                 "K/T整帧留出协议完成"],
        conditions=["仅主set checkerboard参与配对;checkerboard2为另一SL-only组",
                    "检测输入为本轮MATLAB自动网格版本;不与首轮SB优先版本数字拼成提升表",
                    "约-10.4mm/m距离趋势未归因,作为参考前见B/C包诊断"],
        upgrade="B/C包完成误差归因后可作为2x2参考链候选",
        evidence=["docs/calibration/experiments/20260930_reference_checks.md",
                  "docs/calibration/experiments/20260930_extrinsic_objectives.md"]),
    "20251031": dict(stratum="conditional",
        reasons=["两种T目标下留出残差仍大(Z MAE约12.4/12.7mm,RMS 1.0/1.5px)",
                 "镜前反射镜+保留3x3扫描支线,与1222差异不能全归因板材",
                 "纸板;同范围分层平面RMS中位0.456mm高于1222硬板0.151mm(探索性)"],
        conditions=["残差按角点定位/深度异常/覆盖/处理域分解前不作参考批次",
                    "扫描与noscan输出分别配K与视差单位,不混用"],
        upgrade="完成1031专项分解(R13/R2)后重评",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets/paper_hardboard_common_window.json",
                  "docs/calibration/families.md"]),
    "20260319": dict(stratum="comparable",
        reasons=["两目标同改善批次之一;名义20与SL测20.044一致"],
        conditions=["仅主checker_remap组;次板checker2_remap(SL约25.04mm)单列,不继承主板20mm",
                    "无verified stored K/D,本批K为重估,不作存量K诊断"],
        upgrade="—",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets/camera_observations_README.md"]),
    "20260524": dict(stratum="comparable",
        reasons=["名义20与SL测20.037一致"],
        conditions=["仅主checker_remap组;次板checker2_remap(SL约25.06mm)单列",
                    "小面阵家族;左下/右上已知局部异常区域,全场平均可能掩盖局部问题"],
        upgrade="—",
        evidence=["docs/calibration/families.md"]),
    "20260526": dict(stratum="comparable",
        reasons=["名义25与SL测25.066一致"],
        conditions=["16姿态中11帧配对,5帧SL检测失败已记录"],
        upgrade="—", evidence=[]),
    "20260526_2": dict(stratum="comparable",
        reasons=["名义25与SL测25.053一致"],
        conditions=["32姿态中25帧配对,7帧SL检测失败已记录"],
        upgrade="—", evidence=[]),
    "20260604": dict(stratum="conditional",
        reasons=["仅5个完整可配对网格,仅固定K诊断,保存K/D曾见过这些图像,不能冒充完整内参留出",
                 "焦点状态未知;White/MLA明确借用0526_2"],
        conditions=["不与0526_2合并证明结论普遍性;T差异(约0.314度,14.34mm)不能解释为对焦变化"],
        upgrade="找到独立coef/焦点证据或补齐配对后重评",
        evidence=["docs/calibration/families.md"]),
    "20250802": dict(stratum="comparable",
        reasons=["名义40与SL测40.098一致(pose3组)"],
        conditions=["仅checkboard_pose3组参与LF配对;其他pose组为SL-only,不先假定同一T"],
        upgrade="—", evidence=[]),
    "20250813": dict(stratum="comparable",
        reasons=["名义20与SL测20.045一致"],
        conditions=["E盘另有同族重解码版本,独立性声明时合并计算"],
        upgrade="—", evidence=[]),
    "20250901": dict(stratum="conditional",
        reasons=["两种目标下留出残差均大(Z MAE约22mm,RMS约10px)",
                 "其board set与20250820/board存在33组灰度+XYZ精确副本,非独立观测"],
        conditions=["残差分解前不作参考批次;跨批次普遍性声明中与0820合并为同一观测族"],
        upgrade="完成0901残差分解后重评",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets/source_duplicates.json"]),
    "20250903": dict(stratum="comparable",
        reasons=["名义20与SL测20.057一致"],
        conditions=["raw/depth/depth下28张斜纹纸板已确认为非棋盘,不参与",
                    "E/H盘存在同族重解码/额外帧,独立性声明时合并"],
        upgrade="—",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets/final_cache_closure.json"]),
    "20250820": dict(stratum="conditional",
        reasons=["像素残差大(RMS 2.788/7.367px);十字板+USAF背景,目标类型与普通12x9不同"],
        conditions=["仅checkboard(15mm)组参与配对;board(10.015mm)/board2(10.411mm)为SL-only且名义未核",
                    "board set与0901共享精确副本,独立性声明合并计算"],
        upgrade="核对board/board2名义来源与像素残差分解后重评",
        evidence=["docs/calibration/families.md"]),
    "20241013": dict(stratum="conditional",
        reasons=["主checkboard组名义15与SL测15.034一致,但平面RMS中位1.48mm为已配对批次最高,Z MAE 11.5/8.9mm相对大",
                 "同日期real目录存在同stem异场景与SL精确副本混入(不影响checkboard组本身)"],
        conditions=["仅checkboard组;real目录整体单列排除;板形/反射/SL噪声混杂需分层"],
        upgrade="板面残差归因(B包)后重评",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets/camera_observations_README.md"]),
    "20241025": dict(stratum="excluded",
        reasons=["历史名义15mm与SL测20.063mm冲突(>5%筛查标记);像素目标Z MAE约531mm",
                 "图像仅辨认GP290 12*9,无独立20mm印字;未擅自改参数"],
        conditions=["不进入普通毫米级精度排名;保留为尺度冲突诊断资产;原值保留"],
        upgrade="找到独立尺量或印刷/标定来源证据后重评;SL定尺假设仅可用于明确标注的敏感性试验",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets.md"]),
    "20241111": dict(stratum="conditional",
        reasons=["存在legacy_tmp参数分支(同观测,名义40mm),必须同留出组",
                 "Z MAE 9.44/9.32mm与RMS 3.8/4.9px在非冲突批次中相对大"],
        conditions=["与legacy_tmp视为同一观测族;任何跨批次独立性声明不得重复计数"],
        upgrade="残差归因后重评",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets/legacy_tmp_pixel_cache_equivalence.json"]),
    "20241125": dict(stratum="comparable",
        reasons=["名义40与SL测40.065一致"],
        conditions=["平面RMS中位约3.0mm为配对批次最高之一;短邻边约40.4与长跨距约40.065不一致已记录,板形/噪声混杂"],
        upgrade="—", evidence=[]),
    "20241126": dict(stratum="excluded",
        reasons=["历史名义40mm与SL测20.051mm冲突;像素目标Z MAE约2144mm",
                 "图像仅辨认GP290 12*9,无独立印字;未擅自改参数"],
        conditions=["不进入普通精度排名;保留为尺度冲突诊断资产"],
        upgrade="同20241025",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets.md"]),
    "20241202": dict(stratum="comparable",
        reasons=["两目标同改善批次之二;名义10与SL测9.978一致"],
        conditions=["real组(狮子场景,板遮挡)单列,不参与本批结论"],
        upgrade="—", evidence=[]),
    "20241224": dict(stratum="conditional",
        reasons=["仅7个配对,固定保存K/D诊断;保存K/D曾见过这些图像"],
        conditions=["不作完整内参留出证据"],
        upgrade="补充独立标定集后重评", evidence=[]),
    "20250317": dict(stratum="comparable",
        reasons=["名义10与SL测10.003一致"],
        conditions=["像差/PSF支线;棋盘为1836x2744浮点派生图,相机/镜头身份未绑定实体"],
        upgrade="—", evidence=["docs/calibration/families.md"]),
    "20250414": dict(stratum="excluded",
        reasons=["历史名义10mm与SL测10.766mm冲突(7.7%);像素目标Z MAE约86.5mm"],
        conditions=["不进入普通精度排名;需追查打印/名义来源"],
        upgrade="找到打印或标定来源证据后重评",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets.md"]),
    "20250515_1": dict(stratum="comparable", reasons=["名义40与SL测40.059一致"], conditions=[], upgrade="—", evidence=[]),
    "20250515_2": dict(stratum="comparable", reasons=["名义40与SL测40.035一致"], conditions=[], upgrade="—", evidence=[]),
    "20251223": dict(stratum="comparable",
        reasons=["名义20与SL测19.990一致"],
        conditions=["checkboardfix为另一SL-only组;E盘checkfix版本帧数不同(18 vs 15),按版本处理"],
        upgrade="—", evidence=[]),
    "20260318": dict(stratum="comparable", reasons=["名义20与SL测20.043一致"], conditions=[], upgrade="—", evidence=[]),
    "20260418": dict(stratum="comparable", reasons=["名义20与SL测20.044一致"], conditions=[], upgrade="—", evidence=[]),
    "20250514": dict(stratum="comparable",
        reasons=["名义40与SL测40.078一致"],
        conditions=["0514 MATLAB精化后以10条精确匹配替换恢复观测,检测版本见观测说明"],
        upgrade="—", evidence=[]),
    "legacy_tmp": dict(stratum="excluded",
        reasons=["20241111同观测参数分支(observation_variant_of=20241111);名义40mm与观测10.016mm冲突",
                 "非独立采集;LF角点差异<=0.000244px仅为中心页提取版本差"],
        conditions=["不进入普通精度排名;不与1111拆分到训练/测试两侧;保留为参数冲突实例"],
        upgrade="无(永久性参数分支记录)",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets/legacy_tmp_pixel_cache_equivalence.json"]),
}

# SL-only groups: "<dataset>/<set>" -> annotation. Groups not listed here get a
# rule-based default (zero-measured -> unknown; measurable -> conditional).
SL_GROUP_ANNOTATIONS = {
    "20241013_real/real": dict(stratum="excluded",
        reasons=["同stem异场景:LF为纹理板而SL为棋盘;SL缓存混入其他set精确副本;测量值紊乱(中位8.86mm)"],
        conditions=["不参与配对或精度比较;映射未恢复前保留证据"],
        upgrade="恢复真实映射后可重新评估单帧",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets/real_pair_domain_preview.png"]),
    "20241202_real/real": dict(stratum="excluded",
        reasons=["测量值紊乱(跨距折算3-116mm);背景板严重遮挡"],
        conditions=["不参与比较"], upgrade="—", evidence=[]),
    "E_20250820__board/checkerboard": dict(stratum="excluded",
        reasons=["测量值紊乱(跨距折算12.8-70.9mm,仿射残差RMS中位101mm);疑似误检/错配"],
        conditions=["不参与比较"], upgrade="逐帧QA后可恢复有效帧", evidence=[]),
    "H_20250916__202509161/checkerboard": dict(stratum="excluded",
        reasons=["观测异常:某帧相邻角点XYZ跳变超过300mm,局部Z跨度超过400mm;平面RMS中位4.26mm",
                 "SL观测异常,不能据平面残差宣称板弯了几十毫米"],
        conditions=["原数据与异常证据保留;不作板形证据"], upgrade="逐帧检查后可恢复非异常帧",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets.md"]),
    "20250820/board2": dict(stratum="unknown",
        reasons=["SL测约10.411mm,名义来源待核(报告点名约10.4/10.8mm观测需核对名义)"],
        conditions=["不定尺;仅作SL原生描述"], upgrade="找到名义/印刷来源后重评",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets.md"]),
    "E_20250820__board2/checkerboard": dict(stratum="unknown",
        reasons=["同20250820/board2(版本关系),约10.411mm名义待核"],
        conditions=["与D盘board2同族处理"], upgrade="同上", evidence=[]),
    "20260319/checker2_remap": dict(stratum="conditional",
        reasons=["0319次板,SL测约25.04mm;无独立名义,不得继承主板20mm"],
        conditions=["仅SL原生几何研究;LF次组观测保留但未独立定尺"], upgrade="独立定尺后可进入配对评估",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets/camera_observations_README.md"]),
    "20260524/checker2_remap": dict(stratum="conditional",
        reasons=["0524次板,SL测约25.06mm;无独立名义,不得继承主板20mm"],
        conditions=["同0319次板"], upgrade="同上", evidence=[]),
    "20251222/checkerboard2": dict(stratum="conditional",
        reasons=["1222另一SL-only组(26帧,SL约25.05mm),与主set的板身份关系未绑定"],
        conditions=["不自动视为同一实体板;仅SL原生研究"], upgrade="明确板身份后重评", evidence=[]),
    "20251031/checkerboard2": dict(stratum="conditional",
        reasons=["1031另一SL-only组(30帧,SL约20.005mm),与主set关系未绑定"],
        conditions=["不自动视为同一实体板;仅SL原生研究"], upgrade="明确板身份后重评", evidence=[]),
    "20251223/checkboardfix": dict(stratum="conditional",
        reasons=["fix后缀组(15帧,SL约20.001mm);处理版本含义未登记"],
        conditions=["与主checkboard组分开;E盘checkfix版本帧数不同,按版本处理"], upgrade="登记fix含义后重评", evidence=[]),
    "20250820/board": dict(stratum="conditional",
        reasons=["SL-only(35帧,约10.015mm);与20250901/board存在33组精确副本"],
        conditions=["独立性声明中与0901 board合并为同一观测族"], upgrade="—",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets/source_duplicates.json"]),
    "P16_20260924/checkerboard": dict(stratum="unknown",
        reasons=["普通棋盘SL测约20.054mm,独立名义未知;仅1个静态场景"],
        conditions=["不能套用0916的25mm板身份;不定尺"], upgrade="找到名义来源后重评",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets/p16_charuco_summary.json"]),
    "20240925/20240925": dict(stratum="unknown",
        reasons=["早期未绑定家族;LF观测unbound;SL可测约19.997mm但名义/实体未知"],
        conditions=["不定尺;不与任何20mm名义自动绑定"], upgrade="绑定实体与名义后重评",
        evidence=["docs/calibration/families.md"]),
    "20241120/checkboard": dict(stratum="unknown",
        reasons=["SL仅1帧可测;LF 36页unbound;名义未建立"],
        conditions=["单帧不构成统计样本"], upgrade="建立配对与名义后重评", evidence=[]),
}

ZERO_MEASURED_REASON = "候选帧棋盘检测/定位全部失败或无有效网格;不代表无棋盘,也不代表质量判定"

UNBOUND_LF_ANNOTATIONS = {
    "20240925": dict(stratum="unknown",
        reasons=["早期家族,17页中13页有检测;实体相机/MLA/名义均未绑定"],
        conditions=["不与任何已知家族合并"], upgrade="绑定实体后重评",
        evidence=["docs/calibration/families.md"]),
    "20240925_gray": dict(stratum="unknown",
        reasons=["20240925的gray JPG组,12页有检测;身份同上"],
        conditions=["同上"], upgrade="同上", evidence=[]),
    "20241120": dict(stratum="unknown",
        reasons=["36页均有检测但未绑定名义;仅1个观测SL配对候选"],
        conditions=["单候选配对不构成留出样本"], upgrade="建立名义与配对后重评", evidence=[]),
    "20241013_real": dict(stratum="excluded",
        reasons=["41页中30页有检测,但同stem配对规则已证失效(场景错配+副本混入)"],
        conditions=["映射未恢复前不参与任何配对"], upgrade="恢复真实映射后逐帧重评",
        evidence=["docs/calibration/experiments/20260930_all_sl_datasets/real_pair_domain_preview.png"]),
    "20241202_real": dict(stratum="unknown",
        reasons=["9页中1页有检测;同狮子场景但背景板严重遮挡,独立物理格距未解"],
        conditions=["不参与配对"], upgrade="—", evidence=[]),
}

SPECIAL_ITEMS = [
    dict(id="20251021_outdoor", kind="special_asset", stratum="unknown",
         reasons=["户外13x13主线;板格距与200mm zoom实值未独立确认;165为脚本依据,20可能随借用K保留"],
         conditions=["不用脚本常数充当实物尺量;不凭借用K证明实际zoom"],
         upgrade="沿原始棋盘/当时脚本/保存参数核对(20251021_sources.md)",
         evidence=["docs/calibration/20251021_sources.md"]),
    dict(id="20250413_depth_still_life", kind="special_asset", stratum="excluded",
         reasons=["唯一缓存为雕塑/相机静物,非棋盘(逐图QA)"],
         conditions=["不作为棋盘资产"], upgrade="无",
         evidence=["docs/calibration/experiments/20260930_all_sl_datasets/final_cache_closure.json"]),
    dict(id="20250903_raw_depth_depth", kind="special_asset", stratum="excluded",
         reasons=["28张全部为斜纹纸板,非棋盘(逐图QA)"],
         conditions=["不作为棋盘资产"], upgrade="无",
         evidence=["docs/calibration/experiments/20260930_all_sl_datasets/final_cache_closure.json"]),
    dict(id="P16_20260806_partial", kind="special_asset", stratum="unknown",
         reasons=["仅有部分SL Z/texture,未确认完整XYZ或SL K;与1222同body但调过焦"],
         conditions=["不凭空重建原生XYZ;焦点状态与1222分开"],
         upgrade="确认完整XYZ/SL K后可测", evidence=["docs/calibration/families.md"]),
    dict(id="0319_0524_extrinsic_all_legacy", kind="special_asset", stratum="excluded",
         reasons=["旧extrinsic_all混板试跑已标INVALID"],
         conditions=["不复用;最终外参以各批extrinsic_verified为准"], upgrade="无",
         evidence=["docs/calibration/experiments/20260930_all_sl_datasets.md"]),
    dict(id="20260916_0924_deploy_line", kind="special_asset", stratum="conditional",
         reasons=["用户确认0916->0924对焦未动;安装可能动过(带保留回忆);LF-SL T与机器人手眼是不同相对关系",
                  "0924普通棋盘SL约20.054mm,名义未知;0916可见DFvision Q12-340-25标识"],
         conditions=["光学对焦状态与安装外参分开核验;coef接近不证明T没变"],
         upgrade="分别比较光学资产、LF-SL T与手眼后形成参数复用规则(R12)",
         evidence=["docs/calibration/families.md"]),
    dict(id="P16_20260924_charuco", kind="special_asset", stratum="conditional",
         reasons=["ChArUco板capture元数据15mm(ID约束测量,SL长跨距约15.029mm);单静态场景,无同步/独立姿态证明",
                  "15mm为保存的板元数据,非制造长度认证"],
         conditions=["不作跨相机外参验证;单场景不作多姿态留出"],
         upgrade="多姿态采集后可进入配对评估",
         evidence=["docs/calibration/experiments/20260930_all_sl_datasets/p16_charuco_summary.json"]),
]

# Scale-conflict items for the labeled counterfactual check.
CONFLICT_ITEMS = {
    "20241025": {"sl_set": "checkboard", "candidate_mm": 20.0628,
                 "candidate_label": "SL定尺假设(长跨距折算中位20.063mm)"},
    "20241126": {"sl_set": "checkboard", "candidate_mm": 20.0510,
                 "candidate_label": "SL定尺假设(长跨距折算中位20.051mm)"},
    "20250414": {"sl_set": "checkboard", "candidate_mm": 10.7664,
                 "candidate_label": "SL定尺假设(长跨距折算中位10.766mm)"},
    "legacy_tmp": {"sl_set": "checkboard", "candidate_mm": 10.0156,
                   "candidate_label": "1111同观测的10mm名义假设(SL长跨距折算10.016mm)"},
}


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def norm_group(path):
    """Normalize a source path to a coarse group token for family grouping."""
    p = path.replace("\\", "/")
    m = re.search(r"decoded_cache/([^/]+)/([^/]+)", p)
    if m:
        return "decoded:" + m.group(1) + "/" + m.group(2)
    m = re.search(r"(?:Dataset|rawdata)/([^/]+)/(.*)$", p)
    if m:
        rest = m.group(2)
        if re.search(r"\.[A-Za-z0-9]+$", rest):
            rest = re.sub(r"/[^/]+$", "", rest)
        return m.group(1) + "/" + rest
    m = re.search(r"^([A-Za-z]:/[^/]+(?:/[^/]+)?)/", p)
    return m.group(1) if m else p


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", default="docs/calibration/experiments/20260930_all_sl_datasets")
    ap.add_argument("--out", default="docs/calibration/experiments/20260930_qualification_inventory")
    args = ap.parse_args()
    ev = args.evidence
    os.makedirs(args.out, exist_ok=True)

    extrinsic = load_json(os.path.join(ev, "extrinsic_summary.json"))
    board = load_json(os.path.join(ev, "board_summary.json"))
    camcov = load_json(os.path.join(ev, "camera_observation_coverage.json"))
    dups = load_json(os.path.join(ev, "source_duplicates.json"))
    bpf = pd.read_csv(os.path.join(ev, "board_per_frame.csv"))

    items = []
    problems = []

    # Paired SL set per LF batch, recovered mechanically from input_selection.
    paired_gid = {}
    for row in extrinsic:
        ds = row["dataset"]
        sel_path = os.path.join(ev, "extrinsics", ds, "input_selection.json")
        if not os.path.exists(sel_path):
            problems.append(f"missing input_selection for {ds}")
            continue
        sel = load_json(sel_path)
        prefixes = sorted({k.split("/")[0] for k in sel.get("included_keys", []) if "/" in k})
        if len(prefixes) != 1:
            problems.append(f"{ds}: expected 1 paired set, got {prefixes}")
        if prefixes:
            paired_gid[f"{ds}/{prefixes[0]}"] = ds

    # ---- 1. LF-SL paired batches (28 rows incl. legacy_tmp branch) ----
    for row in extrinsic:
        ds = row["dataset"]
        ann = BATCH_ANNOTATIONS.get(ds)
        if ann is None:
            problems.append(f"missing batch annotation: {ds}")
            ann = dict(stratum="unknown", reasons=["未登记"], conditions=[], upgrade="待登记", evidence=[])
        if row.get("gross_nominal_conflict") and ann["stratum"] != "excluded":
            problems.append(f"{ds}: gross_nominal_conflict but annotated {ann['stratum']}")
        nominal = row.get("nominal_from_saved_world_mm")
        sl_pitch = row.get("SL_endpoint_pitch_median_mm")
        items.append(dict(
            id=ds, kind="lf_sl_paired_batch", stratum=ann["stratum"],
            frames_paired=row.get("frames"), protocol=row.get("protocol"),
            observation_variant_of=row.get("observation_variant_of"),
            nominal_square_mm_original=nominal,
            sl_endpoint_pitch_median_mm=sl_pitch,
            sl_over_nominal=(sl_pitch / nominal) if (nominal and sl_pitch) else None,
            gross_nominal_conflict=row.get("gross_nominal_conflict", False),
            z_mae_mm_pixel_objective=row["pixel"]["z_mae_frame_equal_mm"],
            z_mae_mm_rigid3d_objective=row["rigid3d"]["z_mae_frame_equal_mm"],
            pixel_rms_median_px_pixel_objective=row["pixel"]["pixel_rms_frame_median"],
            pixel_rms_median_px_rigid3d_objective=row["rigid3d"]["pixel_rms_frame_median"],
            n_excluded_frames=len(row.get("excluded") or []),
            reasons=ann["reasons"], conditions_for_use=ann["conditions"],
            upgrade_path=ann["upgrade"], evidence=ann["evidence"],
            result_source=row.get("source"), annotation_origin="curated",
        ))

    # ---- 2. SL-native groups ----
    consumed_sl_annotations = set()
    for g in board["groups"]:
        gid = f"{g['dataset']}/{g['set']}"
        if gid in paired_gid:
            continue
        ann = SL_GROUP_ANNOTATIONS.get(gid)
        measured = g.get("measured", 0)
        origin = "curated"
        if ann is None:
            if measured == 0:
                ann = dict(stratum="unknown", reasons=[ZERO_MEASURED_REASON],
                           conditions=["不据此宣称无棋盘"], upgrade="逐帧QA后更新覆盖状态", evidence=[])
                origin = "rule:zero_measured"
            else:
                ann = dict(stratum="conditional",
                           reasons=["SL原生可测但无独立LF配对/独立名义;仅用于SL-板几何研究"],
                           conditions=["不进入外参精度比较;独立性声明先查观测族"],
                           upgrade="建立配对与名义后重评", evidence=[])
                origin = "rule:sl_only_measurable"
        else:
            consumed_sl_annotations.add(gid)
        m = g.get("metrics") or {}
        items.append(dict(
            id=gid, kind="sl_only_group", stratum=ann["stratum"],
            frames_attempted=g.get("attempted"), frames_measured=measured,
            grid_shapes=g.get("grid_shapes"),
            sl_endpoint_pitch_median_mm=(m.get("median_endpoint_pitch_mm") or {}).get("median"),
            plane_rms_median_mm=(m.get("plane_rms_mm") or {}).get("median"),
            reference_mean_z_median_mm=(m.get("reference_mean_z_mm") or {}).get("median"),
            tilt_median_deg=(m.get("tilt_from_reference_z_deg") or {}).get("median"),
            nominal_square_mm_original=None,
            reasons=ann["reasons"], conditions_for_use=ann["conditions"],
            upgrade_path=ann["upgrade"], evidence=ann["evidence"],
            result_source=g.get("source_summary"), annotation_origin=origin,
        ))
    for gid in SL_GROUP_ANNOTATIONS:
        if gid not in consumed_sl_annotations:
            problems.append(f"SL group annotation not consumed (key mismatch?): {gid}")

    # ---- 3. Unbound LF sets ----
    for u in camcov.get("unbound", []):
        ann = UNBOUND_LF_ANNOTATIONS.get(u["dataset"])
        if ann is None:
            problems.append(f"missing unbound annotation: {u['dataset']}")
            continue
        items.append(dict(
            id="unbound_lf/" + u["dataset"], kind="unbound_lf_set", stratum=ann["stratum"],
            image_page_observations=u["image_page_observations"],
            detected_nonempty=u["detected_nonempty"],
            nominal_square_mm_original=None,
            reasons=ann["reasons"], conditions_for_use=ann["conditions"],
            upgrade_path=ann["upgrade"], evidence=ann["evidence"],
            result_source=u["source"], annotation_origin="curated",
        ))

    # ---- 4. Special items ----
    for sp in SPECIAL_ITEMS:
        items.append(dict(sp, nominal_square_mm_original=None, annotation_origin="curated"))

    # ---- 5. Observation families (holdout grouping) ----
    uf = UnionFind()
    for key in ("exact_observation_clusters", "equivalent_observation_clusters"):
        for cl in dups.get(key, []):
            tokens = [norm_group(m["group"]) for m in cl["members"]]
            for other in tokens[1:]:
                uf.union(tokens[0], other)
    for pr in dups["gray_equal_xyz_different"]:
        uf.union(norm_group(pr["a"]), norm_group(pr["b"]))
    fam_members = defaultdict(set)
    for token in uf.parent:
        fam_members[uf.find(token)].add(token)
    multi_families = sorted((sorted(v) for v in fam_members.values() if len(v) > 1),
                            key=lambda v: (-len(v), v[0]))

    # Map each item to the family tokens of its SL source groups.
    bpf = bpf.assign(group_token=bpf["source_gray"].map(lambda p: norm_group(os.path.dirname(str(p)))))
    item_family_map = {}
    for it in items:
        ds_set = None
        if it["kind"] == "lf_sl_paired_batch":
            gid = next((g for g, d in paired_gid.items() if d == it["id"]), None)
            ds_set = gid.split("/", 1) if gid else None
        elif it["kind"] == "sl_only_group":
            ds_set = it["id"].split("/", 1)
        if not ds_set:
            continue
        sub = bpf[(bpf["dataset"] == ds_set[0]) & (bpf["set"] == ds_set[1])]
        roots = sorted({uf.find(t) for t in sub["group_token"]})
        item_family_map[it["id"]] = roots

    family_rules = [
        dict(rule="同一精确/等效副本簇或灰度相同版本对进入同一留出组",
             evidence="source_duplicates.json (222 exact clusters, 274 gray-equal XYZ-nonexact pairs)"),
        dict(rule="legacy_tmp与20241111为同观测参数分支,永不拆到训练/测试两侧",
             evidence="legacy_tmp_pixel_cache_equivalence.json; extrinsic_summary observation_variant_of"),
        dict(rule="重解码版本与原缓存为同一采集的不同处理版本;共同有效点与各版本全部有效点分别报告",
             evidence="source_duplicate_variants.json"),
    ]

    # ---- 6. Labeled counterfactual for scale-conflict items ----
    counterfactuals = []
    for ds, spec in CONFLICT_ITEMS.items():
        row = next((r for r in extrinsic if r["dataset"] == ds), None)
        if row is None:
            problems.append(f"counterfactual: no extrinsic row for {ds}")
            continue
        sub = bpf[(bpf["dataset"] == ds) & (bpf["set"] == spec["sl_set"])]
        if sub.empty:
            problems.append(f"counterfactual: no board_per_frame rows for {ds}/{spec['sl_set']}")
            continue
        s_nom = row["nominal_from_saved_world_mm"]
        s_cand = spec["candidate_mm"]
        mean_z = float(sub["reference_mean_z_mm"].mean())
        scale_factor = s_nom / s_cand
        pred_bias = mean_z * (scale_factor - 1.0)
        pred_mae = abs(pred_bias)
        obs = row["pixel"]
        diag = (row.get("diagnostics") or {}).get("interleaved", {})
        t_delta = None
        for d in diag.values():
            if isinstance(d, dict) and "median_rigid3d_minus_pixel_translation_xyz_mm" in d:
                t_delta = d["median_rigid3d_minus_pixel_translation_xyz_mm"][2]
                break
        counterfactuals.append(dict(
            dataset=ds,
            hypothesis=f"若真实格距为候选值{s_cand}mm({spec['candidate_label']}),且唯一误差为名义尺度",
            nominal_mm_original=s_nom, candidate_mm=s_cand,
            scale_factor_nominal_over_candidate=scale_factor,
            mean_frame_z_mm=mean_z,
            predicted_z_bias_mm_at_mean_z=pred_bias,
            predicted_z_mae_mm_scale_only=pred_mae,
            observed_z_mae_mm_pixel_objective=obs["z_mae_frame_equal_mm"],
            observed_z_bias_mm_pixel_objective=obs["z_bias_frame_equal_mm"],
            observed_over_predicted_mae=(obs["z_mae_frame_equal_mm"] / pred_mae) if pred_mae else None,
            fitted_T_delta_z_mm_rigid3d_minus_pixel=t_delta,
            label="反事实症状检验:仅检验纯尺度误差假设与观测幅度是否吻合;不确认实物尺寸;"
                  "PnP深度正比于名义尺为(弱)透视近似,未考虑SL自身误差",
        ))

    # ---- 7. Coverage/consistency checks ----
    n_batches = sum(1 for it in items if it["kind"] == "lf_sl_paired_batch")
    if n_batches != len(extrinsic):
        problems.append(f"batch items {n_batches} != extrinsic rows {len(extrinsic)}")
    n_sl = sum(1 for it in items if it["kind"] == "sl_only_group")
    if n_sl + len(paired_gid) != len(board["groups"]):
        problems.append(f"sl_only {n_sl} + paired {len(paired_gid)} != board groups {len(board['groups'])}")
    for it in items:
        if it["stratum"] not in STRATA:
            problems.append(f"{it['id']}: bad stratum {it['stratum']}")
    strata_counts = {s: sum(1 for it in items if it["stratum"] == s) for s in STRATA}
    kind_counts = defaultdict(int)
    for it in items:
        kind_counts[it["kind"]] += 1

    inventory = dict(
        generated=datetime.date.today().isoformat(),
        script="scripts/calibration_validation/e06_qualification_inventory/build_qualification_inventory.py",
        scope="Package A of docs/calibration/next_experiments.md; evidence from the 2026-09-30 all-SL round; "
              "no new measurement, no source/production modification",
        inputs=[os.path.join(ev, name) for name in (
            "extrinsic_summary.json", "board_summary.json", "board_per_frame.csv",
            "camera_observation_coverage.json", "source_duplicates.json",
            "sl_measurement_coverage.json", "final_cache_closure.json",
            "legacy_tmp_pixel_cache_equivalence.json", "p16_charuco_summary.json")],
        strata_definitions=STRATA_DEFINITIONS,
        counts=dict(total_items=len(items), by_stratum=strata_counts, by_kind=dict(kind_counts)),
        items=items,
        observation_families=dict(
            rules=family_rules,
            multi_member_families=multi_families,
            batch_level_families=[["20241111", "legacy_tmp"]],
            item_family_map=item_family_map,
        ),
        scale_conflict_counterfactuals=counterfactuals,
        checks=dict(problems=problems),
    )

    os.makedirs(args.out, exist_ok=True)
    json_path = os.path.join(args.out, "qualification_inventory.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(inventory, f, ensure_ascii=False, indent=1)

    csv_path = os.path.join(args.out, "qualification_inventory.csv")
    cols = ["id", "kind", "stratum", "annotation_origin", "frames_paired", "frames_measured",
            "nominal_square_mm_original", "sl_endpoint_pitch_median_mm", "sl_over_nominal",
            "z_mae_mm_pixel_objective", "z_mae_mm_rigid3d_objective",
            "pixel_rms_median_px_pixel_objective", "pixel_rms_median_px_rigid3d_objective",
            "first_reason", "first_condition", "upgrade_path"]
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for it in items:
            row = dict(it)
            row["first_reason"] = " | ".join(it.get("reasons") or [])
            row["first_condition"] = " | ".join(it.get("conditions_for_use") or [])
            w.writerow(row)

    print(f"items={len(items)} strata={dict(strata_counts)} kinds={dict(kind_counts)}")
    print(f"families(multi)={len(multi_families)} counterfactuals={len(counterfactuals)}")
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")
    if problems:
        print("PROBLEMS:")
        for p in problems:
            print(" -", p)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
