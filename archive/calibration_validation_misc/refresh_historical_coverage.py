"""Publish scoped experiment coverage from completed historical research outputs.

Existing source/claim records are retained. A new executed cell always includes
the report, actual batch subset and metric boundary; E never means passed.

Do not run main() casually: it also rewrites text in docs/calibration/README.md,
conclusions.md and families.md. coverage_matrix.md is not a pure render of
coverage_matrix.json (the MER3 rows were placed by hand in 618464d), so wording
changes go into both files; call render_markdown() only to diff.
"""

from __future__ import annotations

from configs.contracts import RUNS_ROOT

import json
from collections import Counter
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
DOC = REPO / "docs/calibration"
TMP = RUNS_ROOT / 'calibration'
DATE = "2026-10-09"
PUBLISH_DATE = "2026-10-11"
CHECKS = ["white_mla", "kd", "independent_pnp", "native_reference",
          "lf_reference_transform", "corner_epi", "model_depth", "inverse_depth",
          "field", "photometric", "cd"]
NEW_WORKGROUPS = {
    "early-2d-0925": ("20240925二维棋盘，设备身份未绑定", ["20240925"],
                       "单视角JPEG；E23单位网格K/D；同日期SL不视为已配对"),
    "early-2d-1120": ("20241120二维棋盘，设备身份未绑定", ["20241120"],
                       "12帧×3重复页；E23单位网格K/D，非多角度LF"),
    "paired-0414-conflict": ("20250414名义尺度冲突诊断", ["20250414"],
                              "名义板尺与SL长度冲突；只作条件诊断"),
    "paired-1223-unbound": ("20251223配对参考链，硬件未绑定", ["20251223"],
                            "已有中心棋盘/SL来源；角域与硬件身份不由日期继承"),
    "paired-0318-unbound": ("20260318配对参考链，硬件未绑定", ["20260318"],
                            "独立保存中心观测和参考链；不并入0319"),
    "paired-0418-unbound": ("20260418配对参考链，硬件未绑定", ["20260418"],
                            "独立保存中心观测和参考链；不由图像尺寸指认相机"),
    "sl-h0509": ("H20250509原生SL子集，LF配对未证", ["H:20250509:SL_sources"],
                  "E29命名原生SL来源；与0814关系保留推断，不自动合并采集身份"),
}
EXPERIMENTS = {
    "E24": ("observer_failure_followup", "0319尾部与0524三观察器", "whole-frame paired conditional diagnostics"),
    "E25": ("historical_corner_expansion", "20批角点、距离留出及曲线", "interleaved5 and depth3, train-only K/T/A/C/field"),
    "E26": ("historical_frontend_checks", "White/MLA/曝光与历史光度", "asset recomputation, exposure holdout and retained image-holdout photo evidence"),
    "E27": ("historical_intrinsic_models", "K/D模型及参考链", "paired whole-frame holdout with four intrinsic models; stored-K separate"),
    "E28": ("deploy_history_validation", "Ubuntu LF-only及迁移", "conditional held-out selected rosters, five sessions and twenty directed transfers"),
    "E29": ("sl_native_residual_all_history", "原生SL全历史与取样修正", "native XYZ geometry, corrected S2, observation-group holdout templates"),
    "E30": ("history_model_batch", "V6历史双参考模型列", "fixed original loader plus separate common-intensity diagnostic; train-only output correction"),
    "E31": ("lf_only_angular_checks", "169/64页LF-only及PSF", "bounded real-image angular diagnostics, fixed-page 2D K holdout and held-out PSF positions"),
    "E32": ("historical_forward_curve_check", "正向D误差与逆解覆盖", "re-evaluation of fixed E25 fits; all observed forward points retained"),
    "E33": ("historical_field_asset_identity", "field MAT身份及坐标单位", "file-bound point identity and representation audit; no new depth fit"),
    "E34": ("unclassified_reconciliation", "未分类根与新根补查", "bounded metadata and actual-image probes; source readiness is not accuracy"),
    "E35": ("deploy_remaining_sessions", "Ubuntu其余命名会话来源与可执行验证", "named-session source recovery; actual additional numerical subsets explicitly separated from E28 transfers"),
    "E36": ("historical_tof_checks", "早期LF–ToF来源、覆盖与页间反例", "41 named registered depth outputs plus fixed-page image tracking; not native ToF XYZ or absolute accuracy"),
    "E37": ("texture_sl", "原字符纹理板SL二维空间标定与角点对照", "44 characterboard images and 57 checker poses; whole-image field holdout conditional on frozen archived geometry; independent texture LK and source replay"),
    "E38": ("natural_texture", "普通棋盘/场景与角点联合及跨数据验证", "247 real/mixed images and142 bound checker poses; train-only shared A/C+2Dfield five-fold fit, whole-scene holdouts, all221 checker-photo attachment and four directed field transfers; frozen K/T"),
    "E39": ("flatfield_lattice", "RAW平场×MLA格联合验证与K/T重标", "143 White exposure images, five unique sources; source-bound389 RAW checker/scene images, twelve frontends and five-fold curve/2Dfield;214 encoded-corner annex inputs; frontend-specific train-only K/T and same-point angular-range checks"),
    "E40": ("mla_refinement", "MLA圆弧/受约束网格与全局频谱候选的真实RAW验证", "White/synthetic-only candidate generation; five fixed full-grid candidates, core9,389 source-bound RAW, train-only checker curve/2Dfield and frontend-specific K/T; own/all/pairwise support reported"),
    "E41": ("mla_components", "现役MLA组件复用、六组合真实RAW与同目标求解加速", "White-only fixed indexed NCC/circle, matched sparse re-calibration control, spectral seeds/basis and multi-exposure aggregation; six candidates on389 RAW, train-only curve/2Dfield and native-SL K/T; independent25-problem same-objective solver timing"),
    "E42": ("mla_phase", "粗峰窗口反事实、连续/像素积分中心与硬件对应", "FiveWhite sources, actual four-window crossover; three fixed continuous/integrated center observers plus current and matched circle control on389 RAW; train-only curve/field and nativeSL K/T; samehardware cross-lens identities/White response kept separate"),
    "E43": ("mla_holdouts", "固定参考链的整段距离与视场半径留出", "E41 ideal encoded core9 packets and referenceZ/K/T fixed; index5 numerical regression plus depth3/fov3 grouped checker holdouts, same curve/2Dfield complexity; all scene fold diagnostics separate, training support and large positive inverse tails retained"),
    "E44": ("mla_local_joint", "White局部中心与二维角域几何联合检验", "Five fixed-source5x7 White local templates, alpha0/.5/1 actual389RAW; train-only curve/field and nativeSL K/T; discrete normalized White+geometry profiles on existing index5/depth3/fov3 splits; observed finite-response/model-span diagnostics, not physical-center certification"),
    "E45": ("angular_field", "角域耦合二维场与未拟合角步预测", "Frozen E41/E43 encoded core9 and reference geometry; 160 main index5/depth3 fits plus150 source-frame/angular-ring double holdout fits;55 frozen field mode diagnoses; native/perstep, all-source support and scene diagnostics separate"),
    "E46": ("texture_angular", "角域耦合纹理联合与真正二维象限留出", "Original E38 MAT/LK ordinary-image joint fits separate from E43 encoded spatial-quadrant geometry; fixed reference K/T/Z, train-only curve/field and explicit unsupported-node qualifications; no new RAW extraction or inference"),
}
PRIOR_REPORTS = {
    "E06": ("20260930_qualification_inventory.md", "资格/冲突分层，不是独立计量精度"),
    "E07": ("20260930_sl_sampling_residuals.md", "三组取样/模板；旧S2数值与归因按E29修订，S0/S1保留"),
    "E08": ("20260930_kd_stability.md", "四批K/D灵敏度与严格训练折分组；不唯一归因物理环节"),
    "E09": ("20260930_corner_2x2_half_table.md", "1222原37角点链；43帧双参考、输出域折内场"),
    "E10": ("20261002_model_2x2_column.md", "1222模型原44帧/共同43帧；prefield双参考2×2"),
    "E11": ("20261002_model_dspace_correction.md", "1222模型输出校正；按A/C控制变量修订解释"),
    "E12": ("20261004_image_domain_field.md", "1222严格同field训练/测试输入图像域实验，候选处理非生产替换"),
    "E13": ("20261004_pointboard_independent.md", "1222的36个棋盘拟合外pointboard样本；单SL参考族"),
    "E14": ("20261004_reference_divergence_modes.md", "1222参考差异恒等式分解，代数项非独立物理贡献率"),
    "E15": ("20261004_sphere_evaluator.md", "仅合成球/评价器灵敏度，不是真实球面验收"),
    "E16": ("20261005_distance_trend_attribution.md", "1222扰动补偿/距离关联，不排除K/板尺/SL任一环节"),
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def experiment_stamp(eid):
    if eid in {"E45", "E46"}:
        return "20261011"
    if eid in {"E39", "E40", "E41", "E42", "E43", "E44"}:
        return "20261010"
    return "20261009"


def add_workgroups(matrix):
    existing = {f["id"] for f in matrix["families"]}
    for fid, (title, dates, domain) in NEW_WORKGROUPS.items():
        if fid in existing:
            continue
        matrix["families"].append({
            "id": fid, "title": title, "date_members": dates,
            "modalities": ["source-specific; pairing only when explicitly verified"],
            "processing_domain": domain, "scope_is_independent_hardware": False,
            "acquisition_family_or_branch": True,
            "checks": {k: {"status": "U", "evidence_ids": [],
                            "qualification": "未执行/未绑定项保持未知，见具体报告。"} for k in CHECKS},
            "evidence_ids": [], "limitations": domain,
            "next_offline_step": "使用已执行证据；物理身份未绑定不阻塞对应二维/参考链验证。",
            "full_chain_independent_metric_coverage": "not_established",
        })
    kd_candidates = load(TMP / "20261009_unclassified_reconciliation/2d_kd_summary.json")
    by_id = {f["id"]: f for f in matrix["families"]}
    for candidate in kd_candidates:
        source_root, directory = Path(candidate["root"]), Path(candidate["directory"])
        header = candidate.get("size_hw") or ["unknown", "unknown"]
        domain = "x".join(map(str, header))
        suffix = (candidate.get("source_suffix") or "images").lstrip(".")
        fid = f"unbound-2d-{source_root.drive[0].lower()}-{source_root.name}-{directory.name}-{domain}-{suffix}"
        outcome = {k: candidate.get(k) for k in [
            "status", "selected_count", "valid_frames", "pattern_wh", "observer_protocol",
            "page_index0", "image_wh", "source_suffix",
        ]}
        if fid in by_id:
            if by_id[fid].get("source_directory") != str(directory):
                raise ValueError(f"Ambiguous 2D workgroup id: {fid}")
            row = by_id[fid]
            if outcome not in row["e34_protocol_outcomes"]:
                row["e34_protocol_outcomes"].append(outcome)
            if candidate["status"] == "complete":
                row["checks"]["kd"]["status"] = "E"
            continue
        complete = candidate["status"] == "complete"
        qualification = (
            "E34只覆盖列明的固定图像域；各pattern/partial-grid成功及失败见e34_protocol_outcomes。"
            "单位网格，无公制深度或硬件绑定；任一协议完成不代表其余通过。"
        )
        row = {
            "id": fid, "title": f"{source_root.drive}{source_root.name}/{directory.name}二维工作组",
            "date_members": [f"{source_root.drive}{source_root.name}/{directory.relative_to(source_root).as_posix()}@{domain}/{suffix}"],
            "modalities": ["2D image-domain checkerboard; hardware unbound"],
            "processing_domain": candidate["pixel_domain"], "source_root": str(source_root),
            "source_directory": str(directory), "scope_is_independent_hardware": False,
            "e34_protocol_outcomes": [outcome],
            "acquisition_family_or_branch": True,
            "checks": {key: {"status": "U", "evidence_ids": [],
                              "qualification": "没有绑定该项来源，不由二维检查外推。"} for key in CHECKS},
            "evidence_ids": ["E34"], "limitations": qualification,
            "next_offline_step": "使用E34留出证据；不足8图者保留不可约束，不自动补名义格距。",
            "full_chain_independent_metric_coverage": "not_established",
        }
        row["checks"]["kd"] = {"status": "E" if complete else "B", "evidence_ids": ["E34"],
                                  "qualification": qualification}
        matrix["families"].append(row)
        by_id[fid] = row


def retain_prior_report_index(matrix):
    records = matrix["current_experiment_evidence"]
    existing = {r["id"] for r in records}
    for eid, (filename, qualification) in PRIOR_REPORTS.items():
        path = DOC / "experiments" / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        if eid not in existing:
            records.append({"id": eid, "status": "executed_historical",
                            "date": f"{filename[:4]}-{filename[4:6]}-{filename[6:8]}",
                            "report": str(path), "qualification": qualification,
                            "not_independent_metric_truth": True})
    if "E17" not in existing:
        records.append({"id": "E17", "status": "future_optional_not_executed",
                        "report": str(DOC / "next_experiments.md"),
                        "qualification": "独立长跨距/位移为未来可选；当前不采集、不执行、不阻塞。"})
    family = next(f for f in matrix["families"] if f["id"] == "1222")
    for eid in ["E09", "E10", "E11", "E12", "E13", "E14", "E15", "E16"]:
        filename, qualification = PRIOR_REPORTS[eid]
        family.setdefault("current_experiment_subsets", {})[eid] = {
            "batches": ["20251222"], "report": str(DOC / "experiments" / filename),
            "qualification": qualification,
        }
        family["evidence_ids"] = list(dict.fromkeys(family["evidence_ids"] + [eid]))
    for check, eids in {
        "model_depth": ["E10", "E11", "E12", "E13"],
        "field": ["E09", "E11", "E12", "E13"],
        "cd": ["E15"],
    }.items():
        family["checks"][check]["evidence_ids"] = list(dict.fromkeys(
            family["checks"][check]["evidence_ids"] + eids))


def batch_map(matrix):
    mapping = {}
    for family in matrix["families"]:
        if family["id"] in {"unclassified", "1031-scan"}:
            continue
        for batch in family["date_members"]:
            mapping[batch] = family["id"]
    mapping["legacy_tmp"] = "legacy-2024"
    return mapping


def add_evidence(matrix, eid, batches, checks, qualification, *, family_ids=None, check_batch_scopes=None):
    mapping = batch_map(matrix)
    # These are source-workgroup routes, not inferred hardware identities or pairings.
    for batch in batches:
        if batch.startswith(("E_", "H_")) and "__" in batch:
            date = batch.split("__", 1)[0][2:]
            if date == "20250509" and batch.startswith("H_"):
                mapping[batch] = "sl-h0509"
            elif date == "20251031" and batch.startswith("H_"):
                mapping[batch] = "1031-scan"
            elif date in mapping:
                mapping[batch] = mapping[date]
        elif batch in {"20241013_real", "20241202_real"}:
            mapping[batch] = "legacy-2024"
        elif batch == "P16_20260924":
            mapping[batch] = "p16-0924"
    family_ids = list(dict.fromkeys(family_ids or
                                   [mapping[b] for b in batches if b in mapping]))
    stem, title, design = EXPERIMENTS[eid]
    stamp = experiment_stamp(eid)
    report = DOC / "experiments" / f"{stamp}_{stem}_{eid.lower()}.md"
    if not report.is_file():
        raise FileNotFoundError(f"Cannot publish uncompleted evidence: {report}")
    record = {
        "id": eid, "status": "executed", "date": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}", "title": title,
        "families": family_ids, "batches": batches,
        "validation_design": design, "checks": checks,
        "qualification": qualification,
        "report": str(report), "artifact_directory": str(TMP / (
            {"E37": "20261009_texture_sl_e37", "E38": "20261009_natural_texture_e38",
             "E39":"20261010_flatfield_lattice_e39", "E40":"20261010_mla_refinement_e40",
             "E41":"20261010_mla_components_e41", "E42":"20261010_mla_phase_e42",
             "E43":"20261010_mla_holdouts_e43", "E44":"20261010_mla_local_joint_e44",
             "E45":"20261011_angular_field_e45", "E46":"20261011_texture_angular_e46"}.get(eid, f"20261009_{stem}"))),
        "not_independent_metric_truth": True,
        "unbound_batch_keys": [b for b in batches if b not in mapping],
    }
    if check_batch_scopes is not None:record["check_batch_scopes"]=check_batch_scopes
    registry = matrix["current_experiment_evidence"]
    registry[:] = [r for r in registry if r["id"] != eid]
    registry.append(record)
    for family in matrix["families"]:
        if family["id"] not in family_ids:
            continue
        subset = [b for b in batches if mapping.get(b) == family["id"]]
        family.setdefault("current_experiment_subsets", {})[eid] = {
            "batches": subset, "qualification": qualification, "report": str(report),
        }
        if eid not in family["evidence_ids"]:
            family["evidence_ids"].append(eid)
        for key in checks:
            actual_subset=subset if check_batch_scopes is None else [b for b in check_batch_scopes.get(key,subset) if mapping.get(b)==family["id"]]
            if check_batch_scopes is not None and not actual_subset:continue
            cell = family["checks"][key]
            cell["status"] = "E"
            if eid not in cell["evidence_ids"]:
                cell["evidence_ids"].append(eid)
            cell["qualification"] = (
                f"已执行只指该行current_experiment_subsets中的实际子集；最新{eid}: {qualification}"
            )
            cell.setdefault("executed_subsets", {})[eid] = {
                "batches": actual_subset, "qualification": qualification,
            }


def update_experiments(matrix):
    model_summary = load(TMP / "20261009_history_model_batch/summary.json")
    p999_summary = load(TMP / "20261009_history_model_batch/summary_p999.json")
    if model_summary["counts"]["requested_frames"] != 434 or p999_summary["counts"]["requested_frames"] != 221:
        raise ValueError("Do not publish partial E30 model rosters as completed historical coverage")
    corner = load(TMP / "20261009_historical_corner_expansion/summary.json")
    corner_batches = [d["dataset"] for d in corner["family_summaries"]
                      if d.get("status") == "computed"]
    kd = load(TMP / "20261009_historical_intrinsic_models/summary.json")
    kd_batches = [d["dataset"] for d in kd["datasets"] if d["status"] == "complete"]
    add_evidence(matrix, "E24", ["20260319", "20260524"], ["corner_epi", "field"],
                 "0319指定尾部帧分解和0524预选12帧共同角点三观察器；非物理真值仲裁。")
    add_evidence(matrix, "E25", corner_batches, ["corner_epi", "inverse_depth", "field"],
                 "新LK9/LK13、20批434帧；17主批与3尺度诊断分开；不能替代原37-view观察器。")
    add_evidence(matrix, "E26", ["20251031", "20251222", "20260319", "20260524",
                                 "20260526", "20260526_2", "20260604"],
                 ["white_mla"], "实际White/MLA/曝光与处理域复算；前端proxy不等于几何或深度精度。")
    add_evidence(matrix, "E27", kd_batches, ["kd", "independent_pnp", "lf_reference_transform"],
                 "26训练K/T索引项含重复参数分支；22非冲突日期批次466帧；PnP–SL差异不是观察器误差。")
    deploy_fids = ["ubuntu-0703", "ubuntu-0704", "ubuntu-0709", "ubuntu-0811", "ubuntu-0916"]
    deploy_batches = [next(f for f in matrix["families"] if f["id"] == fid)["date_members"][0]
                      for fid in deploy_fids]
    add_evidence(matrix, "E28", deploy_batches,
                 ["kd", "independent_pnp", "corner_epi", "inverse_depth", "field"],
                 "五个历史有效名册418帧条件性整帧留出；无SL；20方向迁移分别固定field或field+A/C。")
    groups = load(TMP / "20261009_sl_native_residual_all_history/group_results.json")
    native_batches = sorted({g["dataset"] for g in groups})
    add_evidence(matrix, "E29", native_batches, ["native_reference"],
                 "59来源/处理输出组1096记录含副本及需QA的自动pattern；866原生观测簇；未认证绝对尺度。")
    add_evidence(matrix, "E30", corner_batches, ["model_depth", "inverse_depth", "field"],
                 "V6原始loader与公共强度诊断分列；原分辨率反射补边；434帧失败/覆盖与共同LK9 mask明确报告。")
    angular_fids = ["legacy-2024", "outdoor-0505", "outdoor-0702", "outdoor-1024",
                    "outdoor-1021", "outdoor-1029", "psf-0317", "0604"]
    angular_batches = ["20240511", "20250505", "20250702", "20251024", "20251021",
                       "20251029", "20250317", "20260604"]
    add_evidence(matrix, "E31", angular_batches, ["corner_epi"],
                 "169页角域与64页页一致性、PSF代理和page0虚拟相机K分开；无独立深度。",
                 family_ids=angular_fids)
    # Fixed page0 defines a virtual 2D camera, not the center view of an unknown layout.
    legacy = next(f for f in matrix["families"] if f["id"] == "legacy-2024")
    legacy["checks"]["kd"]["evidence_ids"] = list(dict.fromkeys(
        legacy["checks"]["kd"]["evidence_ids"] + ["E31"]))
    legacy["checks"]["kd"]["qualification"] += "；E31的20240511仅固定page0，不能称中心相机。"
    add_evidence(matrix, "E32", corner_batches, ["inverse_depth"],
                 "复用E25拟合；正向D全观测与逆向Z/实根/单调性/覆盖分别计数，未新增拟合。")
    add_evidence(matrix, "E33", ["20251222", "20260524", "20260526", "20260526_2"],
                 ["corner_epi", "field"],
                 "四主链106帧9328角点逐文件配对与旧真实行ID一致；24真实MAT坐标自洽非物理精度。")
    kd_workgroups = [f for f in matrix["families"] if f.get("source_directory")]
    add_evidence(matrix, "E34", [f["date_members"][0] for f in kd_workgroups], [],
                 "204旧根逐条登记，原96未知根及新增目录有界复查；二维数值仅限实际执行目录；路由非硬件身份。",
                 family_ids=[f["id"] for f in kd_workgroups])
    remaining = load(TMP / "20261009_deploy_remaining_sessions/summary.json")
    add_evidence(matrix, "E35", remaining["numeric_K_session_ids"], ["kd", "independent_pnp"],
                 "另5个保存名册79帧的测试pose条件重投影；21session来源刷新；无独立公制真值。")
    for fid, prefix, source_ids in [
        ("ubuntu-june", "0620", ["20260620_handeye_v1"]),
        ("ubuntu-0824", "0824", ["flexiv_handeye_replay_20260824_210626", "flexiv_lf_checkerboard_corrected_20260824"]),
    ]:
        family = next(f for f in matrix["families"] if f["id"] == fid)
        protocols = [r["protocol"] for r in remaining["field_results"] if r["protocol"].startswith(prefix)]
        family["current_experiment_subsets"]["E35"]["field_protocols"] = protocols
        for key in ["corner_epi", "inverse_depth", "field"]:
            cell = family["checks"][key]
            cell["status"] = "E"
            cell["evidence_ids"] = list(dict.fromkeys(cell["evidence_ids"] + ["E35"]))
            qualification = "E35只有以下明确名册和分协议；冻结存量K一行为诊断，不作独立K留出。"
            cell["qualification"] = qualification
            cell.setdefault("executed_subsets", {})["E35"] = {
                "batches": source_ids, "field_protocols": protocols, "qualification": qualification,
            }
    session_updates = {r["session_id"]: r for r in remaining["sessions"]}
    for row in matrix["ubuntu_session_reconciliation"]:
        row["bounded_refresh_20261009"] = session_updates[row["session_id"]]
    matrix["inventory_scope"]["ubuntu_named_sessions_refreshed"] = len(session_updates)
    white = next(f for f in matrix["families"] if f["id"] == "ubuntu-white")
    white["checks"]["white_mla"].update(status="E", qualification="E26保存均值White/中心网格代理，不是多曝光响应斜率或深度精度。")
    white["checks"]["white_mla"]["evidence_ids"] = list(dict.fromkeys(
        white["checks"]["white_mla"]["evidence_ids"] + ["E26"]))
    white["evidence_ids"] = list(dict.fromkeys(white["evidence_ids"] + ["E26", "E35"]))
    white.setdefault("current_experiment_subsets", {})["E26"] = {
        "batches": white["date_members"], "qualification": white["checks"]["white_mla"]["qualification"],
        "report": str(DOC / "experiments/20261009_historical_frontend_checks_e26.md"),
    }
    add_evidence(matrix, "E36", ["LF_ToF_paired_data_01", "LF_ToF_paired_data_02"],
                 ["corner_epi"],
                 "41对保存注册depth和64页LF；README声明mm/page29，原生ToF XYZ/K/T未恢复；只做页间代理。")
    tof = next(f for f in matrix["families"] if f["id"] == "tof-pairs")
    tof["checks"]["native_reference"].update(
        status="M", evidence_ids=list(dict.fromkeys(tof["checks"]["native_reference"]["evidence_ids"] + ["E36"])),
        qualification="E36实算保存注册depth的41帧有效性；不是原生ToF XYZ，原生标定精度仍未验证。")
    add_evidence(matrix, "E37", ["20241013", "20241111", "20241126"],
        ["corner_epi", "inverse_depth", "field", "photometric"],
        "44字符板/57棋盘帧；新五折标量/二维角点场、SL纹理细化和联合目标，独立纹理LK；冻结旧K/T，仅field/曲线留出；1126尺度冲突保留。")
    ordinary = load(TMP / "20261009_natural_texture_e38/inputs/input_checks.json")
    ordinary_scored = load(TMP / "20261009_natural_texture_e38/tracker/interleaved5_summary.json")
    if ordinary["natural_published_frames"] != 247 or ordinary["bound_corner_frames"] != 142 \
            or ordinary_scored["evaluated_frame_count"] != 247:
        raise ValueError("Do not publish partial E38 input/scoring coverage")
    add_evidence(matrix, "E38", ["20251031", "20251222", "20260524", "20260526", "20260526_2"],
        ["corner_epi", "inverse_depth", "field", "photometric"],
        "无专门字符板的五批247场景/142绑定棋盘；共享A/C与二维场五折、全221棋盘photo附件、1031整组互留及四方向迁移。固定K/T、SL相对评价、原角点不动；0526含点板/平台；权重候选并报不选测试最优。")
    frontend=load(TMP/"20261010_flatfield_lattice_e39/synthesis/validation.json")
    if not frontend["passed"] or frontend["main_frames"]!=389 or frontend["annex_frames"]!=214 \
            or frontend["white_valid_exposures"]!=143 or frontend["intrinsic_reference_frames"]!=130:
        raise ValueError("Do not publish partial E39 tracks")
    geometric_batches=["20251031","20251222","20260524","20260526","20260526_2"]
    frontend_batches=geometric_batches+["20260319"]
    add_evidence(matrix,"E39",frontend_batches,
        ["white_mla","kd","lf_reference_transform","corner_epi","inverse_depth","field","photometric"],
        "五唯一White源143曝光留出/中心代理；1031复用1222 White但单独重放。五批389 RAW做12前端与折内A/C/二维field，214输入编码域/相位/采样顺序候选附件；142棋盘标K、130独立SL标T并留出。0319仅White/MLA，不填场景/K/T。White均匀度、几何重复性、跟踪覆盖及深度分报；没有时间噪声实测，不改生产。",
        check_batch_scopes={k:(frontend_batches if k in {"white_mla","photometric"} else geometric_batches)
                            for k in ["white_mla","kd","lf_reference_transform","corner_epi","inverse_depth","field","photometric"]})
    refined = load(TMP/"20261010_mla_refinement_e40/synthesis/validation.json")
    if not refined["passed"] or refined["counts"] != dict(frames=389, checker_frames=142, real_frames=247):
        raise ValueError("Do not publish partial E40 refinement comparison")
    add_evidence(matrix, "E40", frontend_batches,
        ["white_mla", "kd", "lf_reference_transform", "corner_epi", "inverse_depth", "field", "photometric"],
        "五源White/合成冻结圆弧及受约束网格、全局频谱候选；五批389 RAW同核心9视角、实际编码观察器与相同复杂度折内A/C/二维field，另重标K/T。自身、全候选和与现役配对共同支持分报；0319仅White，不由代理定位RMS认证光学中心或生产改进。",
        check_batch_scopes={k:(frontend_batches if k=="white_mla" else geometric_batches)
                            for k in ["white_mla","kd","lf_reference_transform","corner_epi","inverse_depth","field","photometric"]})
    components = load(TMP/"20261010_mla_components_e41/synthesis/validation.json")
    if not components["passed"] or components["counts"] != dict(frames=389, checker_frames=142, real_frames=247):
        raise ValueError("Do not publish partial E41 component comparison")
    add_evidence(matrix, "E41", frontend_batches,
        ["white_mla", "kd", "lf_reference_transform", "corner_epi", "inverse_depth", "field", "photometric"],
        "五White源固定格元身份复用原NCC/circle、频谱初值/格距及多曝光质量聚合；六候选389 RAW、300训练折曲线/二维场、350 K/T/1820点包。组件增益相对匹配重标控制与现役分别报告，中心精度无统一提升；25个真实同目标Python问题求解速度比中位3.95倍，数值mask不变。0319仅White；不把White重复性、求解加速或条件参考Z当绝对精度，也不替换生产。",
        check_batch_scopes={k:(frontend_batches if k=="white_mla" else geometric_batches)
                            for k in ["white_mla","kd","lf_reference_transform","corner_epi","inverse_depth","field","photometric"]})
    phase = load(TMP/"20261010_mla_phase_e42/synthesis/validation.json")
    if not phase["passed"] or phase["counts"] != dict(frames=389, checker_frames=142, real_frames=247):
        raise ValueError("Do not publish partial E42 continuous-center comparison")
    add_evidence(matrix,"E42",frontend_batches,
        ["white_mla","kd","lf_reference_transform","corner_epi","inverse_depth","field","photometric"],
        "五源已有White四窗交叉实验证实整数切窗足以复现中心跳变；连续NCC/circle改善跨曝光重复性，积分模型有合成收益但真实深度不统一。五冻结候选389 RAW、250训练参数、300 K/T/1560点包；0526两镜头同格身份与White响应分报，0524旧小面阵异常不混入同机重装。0319仅White；原生/输出方向及标称焦距来源明确。",
        check_batch_scopes={k:(frontend_batches if k=="white_mla" else geometric_batches)
                            for k in ["white_mla","kd","lf_reference_transform","corner_epi","inverse_depth","field","photometric"]})
    holdout = load(TMP/"20261010_mla_holdouts_e43/validation.json")
    if holdout["status"]!="passed":raise ValueError("Do not publish partial E43 grouped holdouts")
    add_evidence(matrix,"E43",geometric_batches,["corner_epi","inverse_depth","field"],
        "冻结E41 ideal实际编码core9、参考Z/K/T及训练资格；index5逐值回归，depth3/fov3只改训练帧组成。55split/3143点包/12572行；四批整段留出仍有field收益，距离外推绝对误差增加。测试板心半径不是完整区域外推；场景各折只作诊断，0524保留为具体硬件/观察器案例，不削弱空间标定一般作用。",
        check_batch_scopes={k:geometric_batches for k in ["corner_epi","inverse_depth","field"]})
    local_root = TMP/"20261010_mla_local_joint_e44"
    local = load(local_root/"synthesis/validation.json")
    local_profile = load(local_root/"joint/summary.json")
    local_response = load(local_root/"identifiability/validation.json")
    local_QA = load(local_root/"validation/final_validation.json")
    if (not local["passed"] or local_profile["point_validation"]["status"]!="passed"
            or local_profile["fit_failures"] or local_response["status"]!="passed" or local_QA["status"]!="passed"):
        raise ValueError("Do not publish incomplete E44 local geometry profiles")
    add_evidence(matrix,"E44",frontend_batches,
        ["white_mla","kd","lf_reference_transform","corner_epi","inverse_depth","field","photometric"],
        "五源24619/24705 White格固定5x7局部模板，alpha0/.5/1真实389 RAW、150曲线/场参数和200 K/T/1040点包；55split训练侧归一White+二维几何离散选择及有限响应自由度诊断。White空间留出五源均改善，固定field态棋盘MAE变化<0.2mm、未有统一几何增益；实际全幅检测位移能量65–96%为视图共同分量，不能简单归为field吸收或认证物理中心。0319仅White；0524旧小面阵异常与0526大面阵分报，不削弱空间标定一般作用，不替换生产包。",
        check_batch_scopes={k:(frontend_batches if k=="white_mla" else geometric_batches)
                            for k in ["white_mla","kd","lf_reference_transform","corner_epi","inverse_depth","field","photometric"]})
    angular_root = TMP/"20261011_angular_field_e45"
    angular = load(angular_root/"geometry/validation.json")
    angular_summary = load(angular_root/"geometry/summary.json")
    angular_modes = load(angular_root/"modes/summary.json")
    if (angular["status"] != "passed" or angular_summary["counts"]["actual_model_fits"] != 310
            or angular_modes["total_frozen_split_fits"] != 55):
        raise ValueError("Do not publish incomplete E45 angular field results")
    add_evidence(matrix,"E45",geometric_batches,["corner_epi","inverse_depth","field"],
        "冻结E41/E43编码core9与参考K/T/Z；160主index5/depth3加150整帧/角圈双重留出拟合、55冻结场模式诊断。50参数线性场保住多数194参数自由场深度收益，1031/1222/0526_2双向角圈有配对收益；0526压缩有代价，二次角域项改善二维但不统一改善Z。十字角域不辨识uxuy，原生/每角步、普通场景重复折及巨大正Z分报；无RAW重提/K/T重标/推理，不替换生产。",
        check_batch_scopes={k:geometric_batches for k in ["corner_epi","inverse_depth","field"]})
    texture_root = TMP/"20261011_texture_angular_e46"
    texture = load(texture_root/"texture_cpu/validation.json")
    texture_independent = load(texture_root/"texture_cpu/independent_validation.json")
    texture_statistics = load(texture_root/"texture_cpu/statistics/summary.json")
    spatial = load(texture_root/"spatial/validation.json")
    if (texture["status"] != "passed" or texture_independent["status"] != "passed"
            or texture_statistics["status"] != "passed"
            or spatial["status"] != "passed" or spatial["actual_scored_cases"] != 16):
        raise ValueError("Do not publish incomplete E46 texture/spatial results")
    add_evidence(matrix,"E46",geometric_batches,["corner_epi","inverse_depth","field","photometric"],
        "两协议分别记账：原E38 MAT/LK五批389源帧，free/角域linear九分支225参数包与150次180迭代优化；固定J.05联合权重方案五批场景有配对收益、棋盘代价并报，非光度单独贡献；同权重J5收益小，640配对逐值复核。另E43编码角点20真正象限组16可执行、5512唯一测试点。整块无观测时bilinear节点欠约束，只作最小范数外推诊断；poly2全局先验四批有收益，0526深度/空间同时外推且尾误差增大。原K/T/Z冻结，非全链独立公制认证；0524旧小面阵异常不削弱一般空间标定，不改生产。",
        check_batch_scopes={k:geometric_batches for k in ["corner_epi","inverse_depth","field","photometric"]})
    tof["processing_domain"] = "64页361×481 uint16容器；声明第29页配准depth double/mm、零无效；角域生成与K/T未知。"
    for fid in ["early-2d-0925", "early-2d-1120"]:
        family = next(f for f in matrix["families"] if f["id"] == fid)
        family["checks"]["kd"].update(status="E", evidence_ids=["E23"],
                                      qualification="E23单位网格二维K/D留出，物理身份未绑定、无公制认证。")
        family["evidence_ids"] = list(dict.fromkeys(family["evidence_ids"] + ["E23"]))


def update_spatial_interpretation(matrix):
    """Keep device/estimator diagnostics distinct from the general calibration claim."""
    policy = {
        "updated": DATE,
        "general_conclusion": "空间标定是校正光场视场/角域系统偏差的关键步骤；跨历史批次、双观察器、图像域与独立pointboard已有直接收益证据。",
        "case_ids": ["0319", "0524"],
        "case_interpretation": "用户报告安装问题的旧小面阵支线；当前负结果用于具体硬件/成像/观察器/分块估计方案排障，不是空间标定的反例。",
        "cause_status": "安装问题来自用户信息；边缘微像模糊和历史图域冲突有文件证据；MLA三维倾斜及各因素的因果贡献未单独分离。",
        "not_established": "同一物理射线的误差随距离/姿态翻号，或静态空间标定原理因此失效。",
        "numerical_policy": "保留所有负结果、尾帧和原统计分母，不删样本或修改数值以强化结论。",
        "route_scope": "角点/模型分块D场、图像warp应用、纹理SL二维光度场、White平场分别记账。E37新增原字符板三批固定历史几何下的五折与重放；E38将普通棋盘/场景与角点联立A/C及完整二维场，新增整组和跨批验证，不要求专门字符板，不冒称重新标K/T或角点重定位。",
        "route_review": "docs/calibration/spatial_calibration_routes.md",
        "legacy_texture_assets": {"status": "new_conditional_whole_image_field_holdout_E37", "batches": ["20241013", "20241111", "20241126"], "original_stacks": 44, "checker_frames": 57, "saved_warped_stacks": 30, "shiftmap_shape_1111_1126": [8, 2, 14, 19], "report": "docs/calibration/experiments/20261009_texture_sl_e37.md"},
        "ordinary_image_joint": {"status": "executed_E38", "batches": ["20251031", "20251222", "20260524", "20260526", "20260526_2"], "real_mixed_frames": 247, "bound_checker_frames": 142, "all_checker_photo_frames": 221, "requested_checker_points": 12496, "scored_common_checker_points": 12472, "scored_common_LK_centers": 148389, "directed_field_transfers": 4, "reference_scope": "frozen K/T; SL-relative, no absolute accuracy certification", "report": "docs/calibration/experiments/20261009_natural_texture_e38.md"},
        "source": "docs/calibration/historical_synthesis.md",
    }
    matrix["spatial_calibration_interpretation"] = policy
    for entry in matrix["current_experiment_evidence"]:
        if entry["id"] in {"E19", "E23", "E24", "E25", "E30"}:
            entry["spatial_calibration_interpretation"] = policy["case_interpretation"]
    for family in matrix["families"]:
        if family["id"] in policy["case_ids"]:
            family["spatial_calibration_case_note"] = policy["case_interpretation"]
            family["checks"]["field"]["interpretation_note"] = policy["case_interpretation"]


def update_roots(matrix):
    path = TMP / "20261009_unclassified_reconciliation/root_reconciliation_updates.json"
    updates = load(path)
    if not isinstance(updates, list):
        raise TypeError("Expected E34 list of per-root records")
    by_root = {r["root"].replace("/", "\\").rstrip("\\").lower(): r for r in updates}
    if len(updates) != 204 or len(by_root) != 204:
        raise ValueError("E34 must retain exactly 204 unique old roots")
    known = {f["id"] for f in matrix["families"]}
    for root in matrix["root_reconciliation"]:
        key = root["root"].replace("/", "\\").rstrip("\\").lower()
        update = by_root[key]
        root["bounded_refresh_20261009"] = update
        # Semantic routing does not assert hardware identity or a same-date pairing.
        candidates = [f for f in update.get("suggested_family_ids", []) if f in known]
        if candidates and root["family_ids"] == ["unclassified"]:
            root["family_ids"] = candidates
        stem = Path(root["root"]).name
        for fid, (_, dates, _) in NEW_WORKGROUPS.items():
            if stem in dates and root["family_ids"] == ["unclassified"]:
                root["family_ids"] = [fid]
        if key == "h:\\20250509" and root["family_ids"] == ["unclassified"]:
            root["family_ids"] = ["sl-h0509"]
        source_groups = [f["id"] for f in matrix["families"]
                         if f.get("source_root", "").replace("/", "\\").lower() == key]
        if source_groups and root["family_ids"] == ["unclassified"]:
            root["family_ids"] = source_groups
        root["category_as_of_20260930"] = root.get("category_as_of_20260930", root["category"])
        root["category"] = update["classification"]
        root["scope_note"] = "E34有界元数据/代表图复查；类别路由不证明硬件身份或同日期LF/SL配对。"
    matrix["inventory_scope"]["root_categories"] = dict(Counter(r["category"] for r in matrix["root_reconciliation"]))
    matrix["inventory_scope"]["root_refresh_date"] = DATE
    matrix["inventory_scope"]["root_refresh_report"] = str(DOC / "experiments/20261009_unclassified_reconciliation_e34.md")
    additions = load(TMP / "20261009_unclassified_reconciliation/new_top_level_entries.json")
    matrix["new_top_level_entries_20261009"] = additions
    matrix["inventory_scope"]["new_top_level_entries"] = len(additions)


def render_markdown(matrix):
    rows = ["# 标定结论覆盖矩阵", "", f"更新：{PUBLISH_DATE}。结构化来源：[coverage_matrix.json](coverage_matrix.json)。",
            "先读[历史综合讨论](historical_synthesis.md)，硬件事实见[家族登记](families.md)。",
            "", "**E表示已执行特定子集，包含正例、负例和诊断，不表示通过精度验收。** "
            "没有任何家族已获得全链独立公制认证。模型2×2已实际执行；其范围由E09/E10及E30名册限定。",
            "", "本表按已有资产实际可回答的问题更新：无SL者保留LF-only/二维K检查，"
            "SL-only不填模型格，角域映射未知不猜中心视角。原始/生产参数未覆盖，当前未采新数据。",
            "", "**空间标定是关键步骤：跨批次、跨观察器和独立场景都有收益。** "
            "0319/0524单列为旧小面阵硬件/成像/观察器与简化估计方案的异常诊断，不是空间标定的反例。"
            "原负结果与分母保留；MLA倾斜是未验证的假设。",
            "", "[纹理板＋SL深度二维空间标定路线](spatial_calibration_routes.md)已补查原代码和44个字符纹理栈，"
            "两批有保存shiftmap及30个warp。[E37](experiments/20261009_texture_sl_e37.md)新增44字符板/57棋盘帧固定旧几何下的五折优化、二维/标量场与纹理联合对照；E25/E30简化D场、E12应用warp与E26旧summary复核分别记账。",
            "", "[E38](experiments/20261009_natural_texture_e38.md)已把没有专门字符板的1031等五批普通图像与角点联立A/C＋二维field：247张real/mixed、142绑定棋盘五折，另全221棋盘photo附件、1031整组场景互留及四方向跨批迁移。K/T固定、SL相对评价，权重和两类留出一起报告，不按目标测试选最优参数。",
            "", "[E39](experiments/20261010_flatfield_lattice_e39.md)已用实际RAW验证平场与MLA：五White源143曝光、五批389棋盘/场景输入及214附件输入；各前端独立训练K/T与同点角域范围对照。0319只增加White/MLA，不扩成其场景或K/T完成；所有分母与候选范围分报。",
            "", "[E41](experiments/20261010_mla_components_e41.md)已实际复用现役NCC/circle、多曝光质量和频谱组件，六组合在同389 RAW重提并另做350 K/T。匹配重标控制分离了重新标定与组件增益：精度变化小且不统一；同目标Python求解组件在25个真实问题加速比中位3.95倍。0319只White，生产标定包未切换。",
            "", "[E42](experiments/20261010_mla_phase_e42.md)用真实四窗交叉定位粗峰跳变，并完成连续/像素积分五候选389 RAW及硬件跨镜头对应；White重复性收益与深度收益分报。[E43](experiments/20261010_mla_holdouts_e43.md)固定参考链，另做整段距离/板心半径留出与覆盖/尾部诊断，不把逐折场景当新样本。",
            "", "[E44](experiments/20261010_mla_local_joint_e44.md)已把连续定位的局部模板接入同389 RAW、各自K/T与三种整帧分组的训练侧联合选择；White更贴中心并未带来统一深度收益。实际共同视图移动与微小相对响应、编码/定位非线性、field自由度分别诊断，不把数值秩当物理中心认证。",
            "", "[E45](experiments/20261011_angular_field_e45.md)进一步验证逐视角场的角域共享：310拟合、双向未拟合角圈预测和55冻结场模式；linear减参保住多数Z收益，二维/角步/场景代价单列。[E46](experiments/20261011_texture_angular_e46.md)分别执行原MAT/LK纹理联合与真正象限留出；整块无数据的bilinear节点不参加有效排名，有全局先验的区域外推保留覆盖与尾部。两个观察器协议不混榜，五批之外不填新执行范围。",
            "", "## 状态与指标", "",
            "M=元数据/表示复核，H=历史数值，E=已执行注明子集，R=输入已定位尚未执行，"
            "B=缺具体来源或条件，U=未知，—=对子集不适用，W=其他任务尚未交付。",
            "", "参考链MAE、观察器预测MAE、图像photo/EPI proxy与独立公制精度是不同对象；"
            "交错/深度/跨会话留出也是不同设计。目录、处理副本和帧数不等于独立采集数量。",
            "", "## 工作组×检查", ""]
    for fields in [CHECKS[:5], CHECKS[5:]]:
        labels = [matrix["check_definitions"][k]["label"] for k in fields]
        rows.append("| 工作组/处理分支 | " + " | ".join(labels) + " |")
        rows.append("|---|" + "---|" * len(fields))
        for family in matrix["families"]:
            rows.append("| " + family["id"] + " | " + " | ".join(
                family["checks"][k]["status"] for k in fields) + " |")
        rows.append("")
    rows.extend(["## 每行的最新实际子集", "",
                 "旧证据索引及完整限定保留在JSON；下面列出本轮实际扩展，不把状态填满整个物理家族。", ""])
    for family in matrix["families"]:
        rows.extend([f"### {family['id']} — {family['title']}", "",
                     "登记成员：" + "、".join(family["date_members"]) + "。",
                     "", "处理域：" + family["processing_domain"] + "。", ""])
        subsets = family.get("current_experiment_subsets", {})
        for eid, subset in subsets.items():
            target = Path(subset["report"]).relative_to(DOC).as_posix()
            batches = ", ".join(subset["batches"]) or "报告中实际命名的源资产"
            rows.append(f"- [{eid}]({target})：{batches}。{subset['qualification']}")
        if not subsets:
            rows.append("本轮未增加该行的全链数值；保留历史结果和具体缺口，不能因其他家族成功补成已验证。")
        rows.extend(["", "原有限定：" + family["limitations"], ""])
        if family.get("spatial_calibration_case_note"):
            rows.extend(["当前空间标定解释：" + family["spatial_calibration_case_note"], ""])
    scope = matrix["inventory_scope"]
    rows.extend(["## 根目录与未覆盖项", "",
                 f"旧清单{scope['root_rows']}根逐条保留，E34增加当前分类与代表证据；新增根单列，不偷偷改变原204分母。",
                 "类别计数：" + "；".join(f"{k}={v}" for k, v in scope["root_categories"].items()) + "。",
                 "", "类别路由不等于硬件身份解决。未检测到棋盘、没有代表图、目录不可访问和语义未绑定分别保存。",
                 "[根目录补查报告](experiments/20261009_unclassified_reconciliation_e34.md)。",
                 "", "Ubuntu21个命名LF标定session已由E35逐项刷新；E28五名册418帧，E35另五名册79帧。"
                 "E35六个field协议只对应44条源路径/89次协议帧出现，不重复计作独立场景。"
                 "其他617个历史session索引未逐一重评分；P16本轮SSH连接未恢复，保留09/25—26快照与本地副本证据，不宣称远端新鲜状态。",
                 "", "仍未建立：独立板长/轴向位移、历史实际曝光、部分设备/对焦身份、混板MAT尾部边界、真实配对球面CD。"
                 "这些缺口只限制对应结论；E17不执行、不阻塞本轮离线扩展。",
                 "", "## 本轮报告索引", "", "| 实验 | 报告 / 范围 |", "|---|---|"])
    for eid, (stem, title, _) in EXPERIMENTS.items():
        stamp=experiment_stamp(eid)
        rows.append(f"| {eid} | [{title}](experiments/{stamp}_{stem}_{eid.lower()}.md) |")
    rows.extend(["", "E01—E23的日期报告、历史数值、反例和撤回记录继续由[大本营](README.md)、"
                 "[结论表](conclusions.md)及JSON的historical_evidence/current_experiment_evidence定位。"
                 "旧报告中的当时计划不覆盖当前执行状态。", ""])
    return "\n".join(rows)


def update_current_text():
    """Bounded wording corrections; historical numerical artifacts are untouched."""
    path = DOC / "conclusions.md"
    content = path.read_text(encoding="utf-8")
    replacements = [
        ("SL角点取样方式影响平面性而几乎不影响格距；残差归因要分板跟随与视场跟随",
         "旧三组汇总中格距变化小；全历史取样与归因按E29修订"),
        ("格距Δ≤0.002mm；平面RMS对取样敏感", "原三组汇总格距Δ≤0.002mm（非全历史误差上界）；平面RMS对取样敏感"),
        ("1031残差纯板跟随", "1031旧板坐标模板相关较强（非唯一物理归因）"),
        ("0901由内参不可约束主导，不能同法解释", "0901的K估计明显不稳定，不能据此唯一定位物理来源"),
        ("待检验假设(观察器与校正状态同时改变；E11已否)",
         "待检验问题（观察器与校正状态同时改变；E11/E12不能据此裁决网络是否学到field）"),
        ("下一步=E17-a独立长跨距测量", "未来可选E17-a独立长跨距测量（当前不执行、不阻塞）"),
        ("坏点率（ppm归一）7.33/16.75 vs 9.74/22.46", "坏点率（ppm归一，E26修正分类编码求和）7.33/7.33 vs 9.74/9.74"),
        ("（0319/0903将先记预测再看收益）", "（原37角点链已由E23检验；E25新LK诊断限制r指标的跨观察器推广）"),
        ("E25新LK反例限制跨观察器推广", "E25新LK诊断限制r指标的跨观察器推广"),
        ("但在小面阵0524出现首个反例（未检出收益）", "旧小面阵0524在当前简化方案下未检出收益，列设备/估计实现诊断"),
        ("0524\"未检出收益\"不排除非静态场结构或参考分辨力限制", "0524当前方案未检出收益用于排查安装/成像、观察器与估计，不作为空间标定一般反例"),
        ("0903检测待页数普查后启动", "0903后续已由E23/E25接入"),
        ("0319少数帧大幅变差来源未归因；0524的A/B偏差仲裁（A侧vs B侧）未在本批定案",
         "0319尾部和0524第三观察器已由E24补算：场的直接作用及A侧定位偏差得到支持，物理真因仍未定位"),
        ("37个工作家族/分支之外仍有未分类根目录。", "工作组与剩余身份缺口按当前覆盖矩阵和E34逐根证据维护。"),
        ("\"图像域>输出域\"与1222结论(≈)家族间不一致", "\"图像域>输出域\"与1222独立pointboard的≈结果不同（棋盘/独立场景范围须区分）"),
    ]
    for old, new in replacements:
        if old in content:
            content = content.replace(old, new)
    path.write_text(content, encoding="utf-8")
    path = DOC / "README.md"
    content = path.read_text(encoding="utf-8")
    content = content.replace("首个校正反例0524（小面阵支线）无显著收益",
                              "0524旧小面阵支线当前简化方案无显著收益（10-09修订：列设备/估计实现异常，不作一般空间标定反例）")
    content = content.replace("新反例否定“高折半r即可选field”“低重投影或稳定K即可认证深度”“模型与角点跨家族等价”等推广",
                              "实现诊断限制“仅凭高折半r认证参数估计”的使用；其他检查限制“低重投影或稳定K即可认证深度”“模型与角点跨家族等价”等推广；不否定空间标定作用")
    path.write_text(content, encoding="utf-8")


def append_family_scope(matrix):
    path = DOC / "families.md"
    content = path.read_text(encoding="utf-8")
    content = content.replace("# 数据家族与采集沿革：更新至2026-09-30",
                              "# 数据家族与采集沿革：更新至2026-10-09")
    marker = "## 2026-10-09：计算工作组与采样语义补充"
    end_marker = "<!-- historical-coverage-20261009-end -->"
    suffix = ""
    if marker in content:
        start = content.index(marker)
        end = content.find(end_marker, start)
        if end < 0:
            raise ValueError("Existing managed family section has no explicit end; preserve it for review")
        suffix = content[end + len(end_marker):]
        content = content[:start].rstrip()
    content += "\n\n" + marker + "\n\n"
    content += (
        f"本次没有新增用户硬件回忆；下列是已有文件上的实际验证。结构化矩阵现有{len(matrix['families'])}工作组/处理分支，不对应同数量的物理相机或板。\n"
        "\n"
        "| 子集 | 当前证据与边界 |\n"
        "|---|---|\n"
        "| 20240925 / 20241120 | E23已完成二维K/D留出；各自作为身份未绑定工作组。没有角域栈也能做二维标定；同日期SL不自动配给LF |\n"
        "| 0319 / 0524 | 用户报告安装问题的旧小面阵支线；当前分块场负结果用于设备/成像/观察器/估计实现诊断，不是空间标定的反例。MLA倾斜的因果作用未单独分离 |\n"
        "| 1013 / 1111 / 1126 characterboard | 原字符纹理板＋SL深度路线有44个原栈，1111/1126有二维shiftmap和30个warp；E37已新增条件五折优化与独立纹理LK；不与pointboard或全部real1目标混同 |\n"
        "| 1031 / 1222 / 0524 / 0526 / 0526_2 普通图像 | E38把247张real/mixed、142绑定棋盘联立A/C/二维field；全221棋盘photo附件、整组及四方向跨批验证已完成；0526含点板/平台，247图不全是自然场景 |\n"
        "| 20250414 | 名义尺度冲突诊断单列，保留原尺度，不用SL自动改实物板尺 |\n"
        "| 20251223 / 20260318 / 20260418 | 有自己的中心观测、K/T留出与E27模型对照；分别建工作组，不并入邻近日期或同图像尺寸相机 |\n"
        "| 0505/0702 169页 | E31证实历史chosen9相对全13×13中心取±2/±4步；1021/1024/1029相应chosen9取±1/±2。保存的9页既不是物理9×9，视差单位也不统一 |\n"
        "| 20240511 64页 | 页面映射未知；固定page0可以定义虚拟二维相机并做K/D留出；该页不是光轴中心，页数也推断不出8×8空间扫描 |\n"
        "| 0916本地staging / Ubuntu | impts逐点同值，像素0-based由K/每图pose绑定；uv_index_base=1描述角域uv，不能拿来给图像点减1 |\n"
        "| 1222不同coef位置 | Dataset根coef与field_calib_assets/coef的A相差2.414%；版本/处理域对齐前，这推断不了焦距漂移；用户确认的焦点沿革不因此修改 |\n"
        "\n"
        "E34逐根补查及新增根单列见[当前覆盖矩阵](coverage_matrix.md)。P16本轮SSH未连通，只使用已保存证据。\n"
    )
    path.write_text(content + "\n" + end_marker + "\n" + suffix, encoding="utf-8")


def main():
    path = DOC / "coverage_matrix.json"
    matrix = load(path)
    add_workgroups(matrix)
    retain_prior_report_index(matrix)
    update_experiments(matrix)
    update_spatial_interpretation(matrix)
    update_roots(matrix)
    matrix["updated"] = PUBLISH_DATE
    matrix["scope"] = (
        "Historical offline synthesis and newly executed E24-E46 on existing D/E/H and named Ubuntu assets; "
        "V6 inference on isolated A1003 outputs; no acquisition, robot/camera operation, production or raw-asset overwrite. "
        "P16 live SSH not refreshed; partial source identities and physical-reference ambiguities remain explicit."
    )
    matrix["authority"]["current_synthesis"] = str(DOC / "historical_synthesis.md")
    matrix["authority"]["historical_snapshots"] = "09/25-30 inventory retained; 10/09 bounded source refresh and named Ubuntu/A1003 numerical work; P16 not live refreshed"
    matrix["update_contract"][3] = (
        "Change a cell to E only for concrete completed numerical evidence and named subset. "
        "1222 model/corner 2x2 E09/E10 is complete; E30 records the expanded model roster and input protocols separately."
    )
    matrix["inventory_scope"]["workgroup_rows"] = len(matrix["families"])
    matrix["inventory_scope"]["workgroups_are_not_independent_hardware"] = True
    ids = [f["id"] for f in matrix["families"]]
    evidence_ids = [e["id"] for e in matrix["current_experiment_evidence"]]
    assert len(ids) == len(set(ids)) and len(evidence_ids) == len(set(evidence_ids))
    assert len(matrix["root_reconciliation"]) == 204
    for family in matrix["families"]:
        assert list(family["checks"]) == CHECKS
        assert family["full_chain_independent_metric_coverage"] == "not_established"
    write(path, matrix)
    (DOC / "coverage_matrix.md").write_text(render_markdown(matrix), encoding="utf-8")
    update_current_text()
    append_family_scope(matrix)
    validation = {"workgroups": len(ids), "root_rows": 204,
                  "current_experiment_ids_unique": True,
                  "new_experiment_reports_exist": True,
                  "root_categories": matrix["inventory_scope"]["root_categories"]}
    write(TMP / "20261009_historical_synthesis/coverage_validation.json", validation)
    print(json.dumps(validation, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
