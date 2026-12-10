"""Entry pages must not fall behind the reports.

Checks, from the repository root:
  1. every report file under docs/calibration/experiments/ is listed in experiments/README.md
  2. for each series (E, M, W) the newest id in the index is linked from docs/calibration/README.md,
     so the page a newcomer reads first cannot keep describing an older state
  3. rows left in the pending table of docs/calibration/errata.md carry a reason in a final extra cell
  4. the live state board docs/calibration/STATE.md exists, stays within STATE_MAX_LINES and carries a
     "最后核对：" date near the top

Exit code 1 on any error; orphan reports are reported as errors too.
"""
import argparse
import json
import re
import sys
from pathlib import Path

D = Path('docs/calibration')
STATE_MAX_LINES = 120


def _load_baseline_errors(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(data, list):
        return {str(item) for item in data}
    if isinstance(data, dict) and isinstance(data.get('errors'), list):
        return {str(item) for item in data['errors']}
    raise ValueError(f'Unsupported baseline JSON format in {path}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--baseline-json',
        default=None,
        help='Optional JSON file of pre-existing baseline errors; exit 0 if current errors are a subset.',
    )
    parser.add_argument(
        '--dump-errors',
        default=None,
        help='Optional output path to write current errors as JSON.',
    )
    args = parser.parse_args(argv)

    errors = []
    index = (D / 'experiments/README.md').read_text(encoding='utf-8')
    home = (D / 'README.md').read_text(encoding='utf-8')
    rows = re.findall(r'^\|\s*([EMW])(\d+)\s*\|[^|]*\|\s*\[[^\]]*\]\(([^)]+)\)', index, flags=re.M)
    listed = {f for _, _, f in rows}
    for f in sorted((D / 'experiments').glob('2*.md')):
        if f.name not in listed and f.name not in index:
            errors.append(f'experiments/{f.name}: not listed in experiments/README.md')
    newest = {}
    for series, num, f in rows:
        if series not in newest or int(num) > newest[series][0]:
            newest[series] = (int(num), f)
    for series, (num, f) in sorted(newest.items()):
        if f not in home:
            errors.append(f'README.md does not link the newest {series} report ({series}{num:02d}, experiments/{f}); '
                          'update the current-status paragraph')
    errata = (D / 'errata.md').read_text(encoding='utf-8') if (D / 'errata.md').exists() else ''
    pending = re.findall(r'^\|\s*(P-\d+)\s*\|(.*)$', errata, flags=re.M)
    for pid, rest in pending:
        cells = [c.strip() for c in rest.strip().strip('|').split('|')]
        if len(cells) < 4 or not cells[-1]:  # a pending row needs a last cell saying why it is still open
            errors.append(f'errata.md: {pid} is still pending without a stated reason')

    state = D / 'STATE.md'
    if not state.exists():
        errors.append('STATE.md: missing; the live state board is the start-of-session read')
    else:
        state_lines = state.read_text(encoding='utf-8').splitlines()
        if len(state_lines) > STATE_MAX_LINES:
            errors.append(f'STATE.md: {len(state_lines)} lines, limit {STATE_MAX_LINES}; '
                          'rewrite entries in place and move finished lines out')
        if not any(re.match(r'最后核对：\d{4}-\d{2}-\d{2}', line) for line in state_lines[:5]):
            errors.append('STATE.md: no "最后核对：YYYY-MM-DD" line near the top')

    newest_str = ', '.join(f'{s}{n:02d}' for s, (n, _) in sorted(newest.items()))
    if args.dump_errors:
        dump_path = Path(args.dump_errors)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'error_count': len(errors),
            'newest_ids': {s: f'{s}{n:02d}' for s, (n, _) in sorted(newest.items())},
            'errors': errors,
        }
        dump_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    if args.baseline_json:
        baseline = _load_baseline_errors(Path(args.baseline_json))
        new_errors = [e for e in errors if e not in baseline]
        for e in new_errors:
            print(e)
        print(
            f'doc_state_check: {len(new_errors)} new error(s) '
            f'(total {len(errors)}, baseline {len(baseline)}); newest ids {newest_str}'
        )
        return 1 if new_errors else 0

    for e in errors:
        print(e)
    print(f'doc_state_check: {len(errors)} error(s); newest ids {newest_str}')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
