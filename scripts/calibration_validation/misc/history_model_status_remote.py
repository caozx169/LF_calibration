"""Compact read-only progress for the isolated E30 worker."""
from collections import Counter
import json
from pathlib import Path

base = Path('/home/disk1/LFdisp/data/experiments/calibration_history_20261009')
result = {}
for name in ['predictions', 'predictions_p999']:
    path = base/name/'progress.json'
    if not path.exists():
        result[name] = dict(records=0)
        continue
    records = json.loads(path.read_text())
    result[name] = dict(records=len(records),
        statuses=dict(Counter(r['status'] for r in records)),
        datasets=dict(Counter(r['dataset'] for r in records)),
        last=records[-1] if records else None)
result['worker_completed'] = (base/'predictions/worker_completed.json').exists()
print(json.dumps(result))
