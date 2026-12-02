"""Entry pages must not fall behind the reports.

Checks, from the repository root:
  1. every report file under docs/calibration/experiments/ is listed in experiments/README.md
  2. for each series (E, M, W) the newest id in the index is linked from docs/calibration/README.md,
     so the page a newcomer reads first cannot keep describing an older state
  3. rows left in the pending table of docs/calibration/errata.md carry a reason in a final extra cell

Exit code 1 on any error; orphan reports are reported as errors too.
"""
import re
import sys
from pathlib import Path

D = Path('docs/calibration')


def main():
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
    for e in errors:
        print(e)
    print(f'doc_state_check: {len(errors)} error(s); newest ids ' + ', '.join(f'{s}{n:02d}' for s, (n, _) in sorted(newest.items())))
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
