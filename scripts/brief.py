"""Start-of-session read for the calibration repository: live state board, repository state, recent runs.

Read-only; no network unless --fetch or --hosts is given.

    python scripts/brief.py            # state board + git + newest runs/ folders
    python scripts/brief.py --fetch    # also fetch origin before counting ahead/behind
    python scripts/brief.py --hosts    # also try each SSH alias in registry/locations.yaml (5 s timeout each)

LFdisp training state is not here; it comes from
    ssh A1003-ts "cd /home/caozx/LFdisp && python3 scripts/brief.py"
"""
import argparse
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'docs/calibration/STATE.md'
LOCATIONS = ROOT / 'docs/calibration/registry/locations.yaml'
LFDISP_BRIEF = 'ssh A1003-ts "cd /home/caozx/LFdisp && python3 scripts/brief.py"'


def git(*args):
    r = subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True, encoding='utf-8')
    return r.stdout.strip() if r.returncode == 0 else ''


def section(title):
    print(f'\n=== {title} ===')


def repo_state(fetch):
    if fetch:
        subprocess.run(['git', '-C', str(ROOT), 'fetch', '--quiet', 'origin'], check=False)
    branch = git('branch', '--show-current')
    head = git('log', '-1', '--format=%h %ad %s', '--date=short')
    print(f'{branch} @ {head}')
    counts = git('rev-list', '--left-right', '--count', '@{u}...HEAD')
    if counts:
        behind, ahead = counts.split()
        note = '' if fetch else ' (against the last fetched origin; --fetch to refresh)'
        print(f'ahead {ahead}, behind {behind} of upstream{note}')
    else:
        print('no upstream configured')
    dirty = [line for line in git('status', '--short').splitlines() if line.strip()]
    print(f'uncommitted entries: {len(dirty)}')
    for line in dirty[:20]:
        print(f'  {line}')
    if len(dirty) > 20:
        print(f'  ... {len(dirty) - 20} more')
    print('recent commits:')
    for line in git('log', '-5', '--format=%h %ad %s', '--date=short').splitlines():
        print(f'  {line}')
    worktrees = [line for line in git('worktree', 'list').splitlines() if line.strip()]
    if len(worktrees) > 1:
        print('worktrees:')
        for line in worktrees:
            print(f'  {line}')


def newest_runs(n=8):
    runs = ROOT / 'runs'
    if not runs.is_dir():
        print('runs/ not present on this machine')
        return
    dirs = sorted((p for p in runs.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in dirs[:n]:
        stamp = datetime.fromtimestamp(p.stat().st_mtime).strftime('%Y-%m-%d %H:%M')
        print(f'  {stamp}  runs/{p.name}/')


def ssh_aliases():
    text = LOCATIONS.read_text(encoding='utf-8')
    aliases = re.findall(r'ssh_alias:\s*([A-Za-z0-9_.-]+)', text)
    return [a for a in dict.fromkeys(aliases) if a != 'null']


def probe(alias):
    try:
        r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', alias, 'exit'],
                           capture_output=True, text=True, timeout=15)
        return alias, 'reachable' if r.returncode == 0 else 'unreachable'
    except subprocess.TimeoutExpired:
        return alias, 'unreachable (timeout)'


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fetch', action='store_true', help='fetch origin before counting ahead/behind')
    parser.add_argument('--hosts', action='store_true', help='probe the SSH aliases registered in locations.yaml')
    args = parser.parse_args(argv)

    section('STATE (docs/calibration/STATE.md)')
    print(STATE.read_text(encoding='utf-8').rstrip())
    section('REPOSITORY')
    repo_state(args.fetch)
    section('NEWEST runs/ FOLDERS (workstation only)')
    newest_runs()
    if args.hosts:
        section('SSH ALIASES')
        with ThreadPoolExecutor(max_workers=8) as pool:
            for alias, status in pool.map(probe, ssh_aliases()):
                print(f'  {alias}: {status}')
    section('LFDISP')
    print(f'  {LFDISP_BRIEF}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
