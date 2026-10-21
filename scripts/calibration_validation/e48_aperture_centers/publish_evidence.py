"""Snapshot completed E48 small evidence; never copy or alter original RAW/assets."""
from pathlib import Path
import hashlib
import json
import shutil

from scripts.calibration_validation.e48_aperture_centers.white_centers import ROOT
from scripts.calibration_validation.common.mla_local_refine_e40 import dump


TARGET = Path('docs/calibration/evidence/20261015_aperture_centers_e48')
FILES = [
    ('protocol.md', 'protocol.md'),
    ('candidate_manifest.json', 'candidate_manifest.json'),
    ('white/identity_mapping.json', 'white/identity_mapping.json'),
    ('white/candidate_summary.json', 'white/candidate_summary.json'),
    ('white/white_study_summary.json', 'white/white_study_summary.json'),
    ('white/repeat_and_grid_comparison.csv', 'white/repeat_and_grid_comparison.csv'),
    ('white/phase_predictability.csv', 'white/phase_predictability.csv'),
    ('white/white_comparison.png', 'white/white_comparison.png'),
    ('white/center_residuals.png', 'white/center_residuals.png'),
    ('synthetic/summary.json', 'synthetic/summary.json'),
    ('synthetic/per_case.csv', 'synthetic/per_case.csv'),
    ('eval/20251222/summary.json', 'index5/summary.json'),
    ('depth3/20251222/summary.json', 'depth3/summary.json'),
    ('geometry_summary/paired_bootstrap.json', 'geometry_summary/paired_bootstrap.json'),
    ('geometry_summary/paired_bootstrap.csv', 'geometry_summary/paired_bootstrap.csv'),
    ('geometry_summary/coverage_totals.csv', 'geometry_summary/coverage_totals.csv'),
    ('geometry_summary/per_frame_with_tails.csv', 'geometry_summary/per_frame_with_tails.csv'),
    ('geometry_summary/validation.json', 'geometry_summary/validation.json'),
    ('eval/intrinsic/20251222/summary.json', 'intrinsic/summary.json'),
    ('eval/intrinsic/validation.json', 'intrinsic/validation.json'),
    ('synthesis/decision_summary.json', 'synthesis/decision_summary.json'),
    ('synthesis/primary_all_common.csv', 'synthesis/primary_all_common.csv'),
    ('synthesis/own_support.csv', 'synthesis/own_support.csv'),
    ('synthesis/intrinsic_paired.json', 'synthesis/intrinsic_paired.json'),
    ('synthesis/intrinsic_paired.csv', 'synthesis/intrinsic_paired.csv'),
    ('synthesis/common_view_summary.json', 'synthesis/common_view_summary.json'),
    ('synthesis/common_view_per_frame.csv', 'synthesis/common_view_per_frame.csv'),
    ('synthesis/depth_differences.png', 'synthesis/depth_differences.png'),
    ('synthesis/reference_chain_differences.png', 'synthesis/reference_chain_differences.png'),
]


def fingerprint(path):
    path = Path(path)
    with path.open('rb') as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
    return dict(bytes=path.stat().st_size, sha256=digest)


def main():
    for rel in ['geometry_summary/validation.json', 'eval/intrinsic/validation.json']:
        assert json.loads((ROOT / rel).read_text())['status'] == 'passed'
    rows = []
    for original, relative in FILES:
        source, target = ROOT / original, TARGET / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        source_hash = fingerprint(source)
        assert fingerprint(target) == source_hash
        rows.append(dict(path=relative, source=str(source.resolve()), **source_hash))
    spec = json.loads((ROOT / 'candidate_manifest.json').read_text())
    grids = [dict(name=c['name'], path=c['grid_yx0_path'], **fingerprint(c['grid_yx0_path']))
             for c in spec['datasets'][0]['candidates']]
    code = [dict(path=str(p), **fingerprint(p))
            for p in sorted(Path(__file__).parent.glob('*.py'))]
    dump(TARGET / 'MANIFEST.json', dict(
        experiment='E48', date='2026-10-15', files=rows, candidate_grid_fingerprints=grids,
        script_fingerprints=code, production_or_original_writes=False,
        boundary='Snapshot integrity and final grid identity; not independent hardware identity or physical ground truth.'))
    print(json.dumps(dict(files=len(rows), bytes=sum(r['bytes'] for r in rows),
                          verified=True, target=str(TARGET.resolve())), ensure_ascii=False))


if __name__ == '__main__':
    main()
