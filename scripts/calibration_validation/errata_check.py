"""Fail when a retired phrase or identifier reappears without citing its errata entry.

Reads docs/calibration/registry/errata.yaml (or --config / LF_ERRATA_YAML). A hit is
accepted only when the same line cites an errata id (ER-xx). Run from the repository root:

    python scripts/calibration_validation/errata_check.py
"""
import argparse
import os
import re
import sys
from pathlib import Path

import yaml

CFG = Path('docs/calibration/registry/errata.yaml')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--config',
        default=None,
        help='Path to errata.yaml (default: LF_ERRATA_YAML env or docs/calibration/registry/errata.yaml)',
    )
    args = parser.parse_args(argv)
    cfg_path = Path(args.config) if args.config else Path(os.environ.get('LF_ERRATA_YAML') or CFG)

    cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
    exclude = [e.replace('\\', '/') for e in cfg['exclude']]
    pats = [(e['id'], re.compile('|'.join(re.escape(p) for p in e['patterns']))) for e in cfg['entries']]
    cited = re.compile(r'ER-\d\d')
    hits = []
    for scan in cfg['scan']:
        for f in sorted(Path(scan['root']).glob(scan['glob'])):
            rel = f.as_posix()
            if any(rel == e or rel.startswith(e) for e in exclude) or '__pycache__' in rel:
                continue
            for n, line in enumerate(f.read_text(encoding='utf-8', errors='replace').split('\n'), 1):
                for er, pat in pats:
                    m = pat.search(line)
                    if m and not cited.search(line):
                        hits.append((rel, n, er, m.group(0)))
    for rel, n, er, word in hits:
        print(f'{rel}:{n}: retired wording "{word}" ({er}) without an errata citation')
    print(f'errata_check: {len(hits)} uncited hit(s) across {len(pats)} entries')
    return 1 if hits else 0


if __name__ == '__main__':
    sys.exit(main())
