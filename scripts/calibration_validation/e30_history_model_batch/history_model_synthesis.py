"""Compose E30 auditable tables without selecting a policy by test error."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import scripts.calibration_validation.common.history_model_batch as M


def read(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def result_rows(summary, ds):
    return [r for r in (summary or {}).get('results', []) if r['dataset'] == ds]


def status_row(summary, ds):
    return next((r for r in (summary or {}).get('datasets', []) if r['dataset'] == ds), None)


def cell(rows, tr='pnp', ev='pnp', state=None):
    return next((r for r in rows if r['train_ref'] == tr and r['eval_ref'] == ev
                 and (state is None or r['state'] == state)), None)


def number(value, digits=2):
    return '—' if value is None or not np.isfinite(value) else f'{value:.{digits}f}'


def ptext(value):
    return '—' if value is None else f'{value:.2g}'


def summary_tables(datasets, out):
    lines = ['| 批次 | 帧 | 原loader PnP raw→field | 原loader SL raw→field | field共同点/参考点(PnP) | field胜场/名义p(PnP) |',
             '|---|---:|---:|---:|---:|---:|']
    for ds in datasets:
        rows = ds['model_loader_saved']['four_grids']
        p, s = cell(rows), cell(rows, 'sl', 'sl')
        if not p or 'raw_mae' not in p:
            lines.append(f"| {ds['dataset']} | {ds['requested_frames']} | 无可比有效逆解 | — | — | — |")
            continue
        tag = ' †' if ds['diagnostic_scale_conflict_or_duplicate_branch'] else ''
        lines.append(f"| {ds['dataset']}{tag} | {p['n']}/{ds['requested_frames']} | "
            f"{number(p['raw_mae'])}→{number(p['dspace_mae'])} | "
            f"{number(s['raw_mae'])}→{number(s['dspace_mae'])} | "
            f"{p['common_points']}/{p['requested_points']} | {p['wins']}/{p['n']}, {ptext(p['wilcoxon'])} |")
    lines += ['', '† 名义尺度冲突或同观测参数支线，只作诊断，不计独立复现。', '',
        '| 高值float批次 | 帧 | 原loader raw→field(PnP) | 共同p99.9 raw→field(PnP) | 原loader raw→field(SL) | 共同p99.9 raw→field(SL) |',
        '|---|---:|---:|---:|---:|---:|']
    for ds in datasets:
        if not ds['joint_stack_p999']['requested']:
            continue
        a = ds['model_loader_saved']['four_grids']
        b = ds['joint_stack_p999']['four_grids']
        vals = [cell(a), cell(b), cell(a, 'sl', 'sl'), cell(b, 'sl', 'sl')]
        pairs = [f"{number(r['raw_mae'])}→{number(r['dspace_mae'])}" if r and 'raw_mae' in r else '无有效逆解' for r in vals]
        lines.append(f"| {ds['dataset']} | {ds['requested_frames']} | {' | '.join(pairs)} |")
    lines += ['', '以上各政策主表各自使用raw/field共同点；政策之间的正式配对比较使用下方严格共同域，不能直接用不同分母的均值作推断。', '',
        '| 批次 | 命名政策 | raw模型/LK9(PnP) | field模型/LK9(PnP) | field模型−LK9 | 帧胜场/名义p | 同点/参考点 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for ds in datasets:
        for policy, key in [('原loader', 'common_LK9_loader_saved'), ('共同p99.9', 'common_LK9_p999')]:
            a, b = cell(ds[key], state='raw'), cell(ds[key], state='dspace')
            if not a or not b:
                continue
            lines.append(f"| {ds['dataset']} | {policy} | {number(a['model_mae'])}/{number(a['LK9_mae'])} | "
                f"{number(b['model_mae'])}/{number(b['LK9_mae'])} | {number(b['mean_model_minus_LK9'])} | "
                f"{b['model_wins']}/{b['n']}, {ptext(b['p'])} | {b['common_points']}/{b['requested_points']} |")
    lines += ['', '| 高值float批次 | 状态 | 同点原loader/共同p99.9(PnP) | p99.9胜场/名义p | 同点/参考点 |',
        '|---|---|---:|---:|---:|']
    for ds in datasets:
        for state in ['raw', 'dspace']:
            r = cell(ds['common_intensity_policies'], state=state)
            if r:
                lines.append(f"| {ds['dataset']} | {state} | {number(r['loader_saved_mae'])}/{number(r['stack_p999_mae'])} | "
                    f"{r['p999_wins']}/{r['n']}, {ptext(r['p'])} | {r['common_points']}/{r['requested_points']} |")
    (out/'tables.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def plots(datasets, out):
    main = [d for d in datasets if not d['diagnostic_scale_conflict_or_duplicate_branch']]
    fig, axes = plt.subplots(1, 3, figsize=(17, 7.5))
    y = np.arange(len(main))
    for i, ds in enumerate(main):
        r = cell(ds['model_loader_saved']['four_grids'])
        if r and 'raw_mae' in r:
            axes[0].plot([r['raw_mae'], r['dspace_mae']], [i, i], color='.7', lw=1)
            axes[0].scatter(r['raw_mae'], i, color='#888888', s=22)
            axes[0].scatter(r['dspace_mae'], i, color='#2463ac', s=25)
        r = cell(ds['joint_stack_p999']['four_grids'])
        if r and 'raw_mae' in r:
            axes[1].plot([r['raw_mae'], r['dspace_mae']], [i, i], color='.7', lw=1)
            axes[1].scatter(r['raw_mae'], i, color='#888888', s=22)
            axes[1].scatter(r['dspace_mae'], i, color='#16a085', s=25)
        for key, color, offset in [('common_LK9_loader_saved', '#2463ac', -.13),
                                   ('common_LK9_p999', '#16a085', .13)]:
            r = cell(ds[key], state='dspace')
            if r:
                axes[2].scatter(r['mean_model_minus_LK9'], i+offset, color=color, s=25,
                    marker='o' if r['p'] < .05 else 'x')
    for ax in axes:
        ax.set_yticks(y, [d['dataset'] for d in main])
        ax.invert_yaxis()
        ax.grid(True, axis='x', alpha=.2)
    axes[0].set_xscale('log')
    axes[1].set_xscale('log')
    axes[2].set_xscale('symlog', linthresh=.5)
    axes[2].axvline(0, color='.5', lw=1)
    axes[0].set_title('Saved loader: raw (gray) -> output field (blue)')
    axes[1].set_title('Joint stack p99.9: raw -> output field (green)')
    axes[2].set_title('Same-mask model minus LK9 after output field\nblue: saved loader; green: joint p99.9')
    axes[0].set_xlabel('Frame-mean held-out MAE (mm), train/eval PnP')
    axes[1].set_xlabel('Frame-mean held-out MAE (mm), train/eval PnP')
    axes[2].set_xticks([-10,-1,0,1,10,100], ['-10','-1','0','1','10','100'])
    axes[2].set_xlabel('MAE difference (mm, symlog); dot nominal p<.05')
    fig.suptitle('E30 historical V6: fixed named input policies; 17 non-conflict batches\nReferences are not certified ground truth; no per-batch test-error policy selection')
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(out/'model_history_overview.png', dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=M.OUT)
    args = ap.parse_args()
    out = args.out
    primary = read(out/'summary.json')
    candidate = read(out/'eval_p999/summary.json')
    lk = read(out/'comparison/summary.json')
    lk_candidate = read(out/'comparison_p999/summary.json')
    policy = read(out/'comparison_intensity/summary.json')
    depth = read(out/'depth3/summary.json')
    depth_candidate = read(out/'depth3_p999/summary.json')
    if not all([primary, candidate, lk, lk_candidate, policy]):
        raise RuntimeError('All five complete evaluation summaries are required before synthesis.')
    manifest = read(out/'inputs/manifest.json')
    repack = read(out/'repack_summary.json')
    datasets = []
    for ds in sorted(set(e['dataset'] for e in manifest['entries'])):
        entries = [e for e in manifest['entries'] if e['dataset'] == ds]
        eligible = entries[0]['dtype'].startswith('float') and max(e['intensity_min_max'][1] for e in entries) > 1.5
        datasets.append(dict(dataset=ds, requested_frames=len(entries),
            diagnostic_scale_conflict_or_duplicate_branch=ds in M.CONFLICTS,
            original_dtypes=sorted(set(e['dtype'] for e in entries)),
            source_shapes=sorted(set(tuple(e['shape']) for e in entries)),
            original_intensity_min_max=[min(e['intensity_min_max'][0] for e in entries),
                                        max(e['intensity_min_max'][1] for e in entries)],
            model_loader_saved=dict(status=status_row(primary, ds), four_grids=result_rows(primary, ds)),
            joint_stack_p999=dict(requested=eligible, status=status_row(candidate, ds),
                                  four_grids=result_rows(candidate, ds)),
            distance_holdout_loader_saved=result_rows(depth, ds),
            distance_holdout_p999=result_rows(depth_candidate, ds),
            distance_holdout_loader_saved_status=status_row(depth, ds),
            distance_holdout_p999_status=status_row(depth_candidate, ds),
            common_LK9_loader_saved=result_rows(lk, ds), common_LK9_p999=result_rows(lk_candidate, ds),
            common_intensity_policies=result_rows(policy, ds)))
    counts = dict(primary=primary['counts'], p999=candidate['counts'],
        depth3=(depth or {}).get('counts'), depth3_p999=(depth_candidate or {}).get('counts'),
        p999_unrequested_frames=len(manifest['entries'])-candidate['counts']['requested_frames'],
        reference_roster_unpaired_exclusions=len(manifest['excluded']),
        lossless_transfer=repack,
        primary_worker_completed=read(out/'predictions/worker_completed.json'))
    inference = {}
    for folder in ['predictions', 'predictions_p999']:
        records = read(out/folder/'completion.json') or []
        measured = [r for r in records if r.get('status') == 'complete']
        inference[folder] = dict(records=len(records), statuses=dict(Counter(r['status'] for r in records)),
            peak_allocated_GB=max((r.get('peak_memory_GB', 0) for r in measured), default=None),
            peak_reserved_GB=max((r.get('peak_reserved_GB', 0) for r in measured), default=None))
    counts['inference'] = inference
    anchors = {p.stem: read(p) for p in [out/'inference_anchor.json',
        out/'corner_sampling_anchor.json', out/'codec_anchor_verification.json',
        out/'curve_field_synthetic_anchor.json'] if p.exists()}
    summary = dict(experiment='E30', counts=counts,
        protocols=dict(model=primary['protocol'], loader_saved=primary['intensity_policy'],
            stack_p999=candidate['intensity_policy'], LK9=lk['protocol'],
            policy_comparison=policy['protocol'],
            LK9_photometry='Each page p0.5..p99.5 to uint8 before fixed LK; this differs from both named V6 policies.',
            interpretation='Complete processing-chain comparison; not an isolated network-capacity test or calibrated metrology truth ranking.',
            repeats='legacy_tmp is an 11-frame conditional parameter/mask subset of 20241111; dates and processing branches are not independent hardware replications.'),
        datasets=datasets, anchors=anchors, audit=read(out/'audit_summary.json'),
        assets=dict(primary='summary.json', p999='summary_p999.json',
            common_LK9_primary='comparison/summary.json', common_LK9_p999='comparison_p999/summary.json',
            common_intensity='comparison_intensity/summary.json',
            distance_primary='depth3/summary.json', distance_p999='depth3_p999/summary.json',
            audit='audit_summary.json', outlier_frames='large_error_frames.csv',
            per_frame_primary='per_frame.csv', per_frame_p999='eval_p999/per_frame.csv'),
        limits=['Only bound raw81 plus LF/SL reference-roster batches were inferred; LF-only/no-stack/unknown-identity assets remain outside this model table.',
            'All geometric fits are outer-train-only; independence from the frozen checkpoint training corpus is not established.',
            'Positive inverse guards and shared masks can lose coverage; complete-state-domain scores and tails remain in per-frame CSVs.',
            'Nominal paired frame-level p values are exploratory across many correlated batches; absence of significance is not equivalence.',
            'A candidate p99.9 representation was specified from image values alone, never selected by evaluation depth; both policies stay visible.',
            'No production calibration pack, raw image, checkpoint, or historical remote run was replaced.'])
    M.dump(out/'summary_complete.json', summary)
    shutil.copyfile(out/'eval_p999/summary.json', out/'summary_p999.json')
    summary_tables(datasets, out)
    plots(datasets, out)
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == '__main__':
    main()
