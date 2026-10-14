"""Validate the calibration knowledge registry and regenerate its views.

Reads docs/calibration/registry/{hardware,datasets,evidence,results,claims}.yaml and
checks them against each other, against coverage_matrix.json and against the
experiment outputs the result rows point to:

  V1 structure   IDs unique, references resolve, reports/outputs exist
  V2 numbers     reported values vs. re-read source values (at reported precision)
  V3 drift       tracked known issues still present / absent in the docs
  V4 hardware    per-claim outcomes grouped by MLA/camera binding
  V5 scope       rows affected by scope rules (e.g. SR-01)

It also computes the X-01 nominal plenoptic-model check.  Writes only the
generated views under docs/calibration/registry/views/.  This checks registry
consistency and transcription, not physical accuracy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import yaml


REPO = Path(__file__).resolve().parents[2]
REG = REPO / "docs/calibration/registry"
VIEWS = REG / "views"
BOUND_GRADES = {"user_confirmed", "file_verified"}
NUM = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?"


def resolve_recorded_path(path):
    """Resolve relocated files without changing stored historical/KI values."""
    mapping = {
        "docs/dataset_inventory.md": "docs/pipeline/dataset_inventory.md",
        "scripts/calibration_validation/validate_historical_delivery.py":
            "scripts/calibration_validation/misc/validate_historical_delivery.py",
    }
    full = Path(mapping.get(str(path), str(path)))
    if full.is_absolute():
        try:
            relative = full.relative_to(REPO)
        except ValueError:
            return full
    else:
        relative = full
    parts = relative.parts
    if len(parts) >= 2 and parts[0] == "tmp":
        root = "runs" if parts[1] == "calibration" or parts[1].startswith("mer3_7x7_") else "scratch"
        relative = Path(root, *parts[1:])
    return REPO / relative


def load_yaml(name):
    return yaml.safe_load((REG / name).read_text(encoding="utf-8"))


def norm_text(value):
    return str(value).replace("−", "-").replace("＋", "+").strip()


def parse_reported(text):
    """Return (lo, hi, tol) for a reported number or range, at its written precision."""
    text = norm_text(text).lower()
    match = re.fullmatch(rf"({NUM})\s*[–~]\s*({NUM})", text)
    parts = [match.group(1), match.group(2)] if match else [text]
    values, tols = [], []
    for part in parts:
        if not re.fullmatch(NUM, part):
            return None
        mantissa, _, exponent = part.partition("e")
        decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
        tols.append(0.5 * 10 ** (int(exponent or 0) - decimals))
        values.append(float(part))
    return min(values), max(values), max(tols)


def get_path(obj, path):
    for part in re.split(r"(?<!\\)\.", path) if path else []:
        part = part.replace(r"\.", ".")  # literal dots in MAT/JSON dictionary keys
        if isinstance(obj, str) and obj.lstrip().startswith("{"):
            obj = json.loads(obj)  # JSON stored inside a CSV cell
        selector = re.fullmatch(r"(\w+)\[(\w+)=([\w.]+)\]", part)
        if selector and isinstance(obj, dict):  # list element by attribute, e.g. candidates[name=x]
            key, attr, want = selector.groups()
            hits = [x for x in obj[key] if str(x.get(attr)) == want]
            if len(hits) != 1:
                raise KeyError(part)
            obj = hits[0]
            continue
        if isinstance(obj, dict):
            obj = obj[part]
        elif isinstance(obj, list) and part.isdigit():
            try:
                obj = obj[int(part)]
            except IndexError as exc:
                raise KeyError(part) from exc
        else:
            raise KeyError(part)
    return obj


class Template(dict):
    def __missing__(self, key):
        raise KeyError(f"template field {key!r} missing from result row")


_cache = {}


def load_source(path):
    if path not in _cache:
        full = resolve_recorded_path(path)
        if not full.exists():
            _cache[path] = None
        elif full.suffix == ".csv":
            with full.open(encoding="utf-8-sig", newline="") as handle:
                _cache[path] = list(csv.DictReader(handle))
        else:
            _cache[path] = json.loads(full.read_text(encoding="utf-8"))
    return _cache[path]


def same(a, b):
    if str(a) == str(b):
        return True
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def select_record(spec, row):
    ctx = Template({k: v for k, v in row.items() if not isinstance(v, (dict, list))})
    path = spec["file"].format_map(ctx)
    data = load_source(path)
    if data is None:
        return None, f"source missing: {path}"
    records = spec.get("records")
    if records:
        try:
            data = get_path(data, records.format_map(ctx))
        except KeyError as exc:
            return None, f"records path {records!r} not found ({exc})"
    if isinstance(data, dict):
        return data, None
    match = {k: v.format_map(ctx) if isinstance(v, str) else v for k, v in spec.get("match", {}).items()}
    hits = [r for r in data if all(same(r.get(k), v) for k, v in match.items())]
    reducers = {"mean": statistics.fmean, "median": statistics.median,
                "min": min, "max": max, "sum": sum}
    if spec.get("aggregate") in reducers and hits:
        # Per-frame/fold records -> one explicitly named summary operation.
        reducer = reducers[spec["aggregate"]]
        return {field: reducer(float(get_path(r, col if isinstance(col, str) else col["col"])) for r in hits)
                for field, col in spec["fields"].items()} | {"_aggregated": len(hits)}, None
    if len(hits) != 1:
        return None, f"{len(hits)} records match {match} in {path}"
    return hits[0], None


def source_value(record, field_spec, field_name=None):
    if isinstance(field_spec, str):
        field_spec = {"col": field_spec}
    if "_aggregated" in record:
        return float(record[field_name])
    agg = field_spec.get("agg")
    if agg == "exists":
        # Explicit schema-presence counts (optional coef keys), not a numeric fallback.
        try:
            get_path(record, field_spec["col"])
        except KeyError:
            return 0.0
        return 1.0
    value = get_path(record, field_spec["col"])
    if agg == "mean":
        value = statistics.fmean(float(v) for v in value)
    elif agg == "median":
        value = statistics.median(float(v) for v in value)
    elif agg in ("min", "max", "sum"):
        value = {"min": min, "max": max, "sum": sum}[agg](float(v) for v in value)
    elif agg == "len":
        value = len(value)
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def compare(reported, value):
    """True if value rounds to the reported text; "rounding" if it only does via an
    intermediate extra digit (double rounding, error <= 0.55 of the last unit)."""
    parsed = parse_reported(reported)
    if parsed is None or not isinstance(value, float) or math.isnan(value):
        return False
    lo, hi, tol = parsed
    if lo - tol - 1e-12 <= value <= hi + tol + 1e-12:
        return True
    if lo - 1.1 * tol - 1e-12 <= value <= hi + 1.1 * tol + 1e-12:
        return "rounding"
    return False


# ---------------------------------------------------------------- V1

def check_structure(hw, datasets, evidence, results, claims, coverage):
    errors, warnings = [], []
    comp_ids = {c["id"] for key in ("cameras", "mlas", "lenses") for c in hw[key]}
    ds_by_id, ev_by_id = {}, {}
    for kind, items, store in [("dataset", datasets, ds_by_id), ("evidence", evidence, ev_by_id)]:
        for item in items:
            if item["id"] in store:
                errors.append(f"duplicate {kind} id {item['id']}")
            store[item["id"]] = item
    row_ids = [r["id"] for r in results["results"]]
    for dup in {i for i in row_ids if row_ids.count(i) > 1}:
        errors.append(f"duplicate result id {dup}")

    workgroups = {f["id"] for f in coverage["families"]}
    for ds in datasets:
        for slot in ("camera", "mla", "lens"):
            ref = (ds.get(slot) or {}).get("id")
            if ref and ref not in comp_ids:
                errors.append(f"{ds['id']}.{slot} -> unknown hardware {ref}")
        if ds.get("workgroup") is None:
            warnings.append(f"{ds['id']} has no coverage-matrix workgroup")
        elif str(ds["workgroup"]) not in workgroups:
            errors.append(f"{ds['id']}.workgroup {ds['workgroup']} not in coverage_matrix.json")

    matrix_reports = {e["id"]: e.get("report") for e in coverage.get("current_experiment_evidence", [])}
    for ev in evidence:
        if not resolve_recorded_path(ev["report"]).is_file():
            errors.append(f"{ev['id']} report missing: {ev['report']}")
        for out in ev.get("outputs") or []:
            if not resolve_recorded_path(out).exists():
                warnings.append(f"{ev['id']} output missing (tmp/ is not versioned): {out}")
        for ds in ev.get("datasets", []):
            if ds not in ds_by_id:
                errors.append(f"{ev['id']} -> unknown dataset {ds}")
        if ev["id"] in matrix_reports and matrix_reports[ev["id"]]:
            if Path(matrix_reports[ev["id"]]).name != Path(ev["report"]).name:
                errors.append(f"{ev['id']} report differs from coverage matrix: {matrix_reports[ev['id']]}")

    for ev in evidence:
        for table in ev.get("generated_tables", []):
            if not resolve_recorded_path(table["generator"]).is_file():
                errors.append(f"{ev['id']} generated table {table['path']}: generator missing {table['generator']}")

    checks = results["checks"]
    generated = generated_tables(evidence)
    for row in results["results"]:
        if row["evidence"] not in ev_by_id:
            errors.append(f"{row['id']} -> unknown evidence {row['evidence']}")
        if row.get("report_table") and row["report_table"] not in generated.get(row["evidence"], set()):
            warnings.append(f"{row['id']}.report_table is not a generated_tables entry of {row['evidence']}")
        for slot in ("dataset", "source_dataset"):
            if row.get(slot) and row[slot] not in ds_by_id:
                errors.append(f"{row['id']}.{slot} -> unknown dataset {row[slot]}")
        for name in as_list(row.get("check")):
            if name not in checks:
                errors.append(f"{row['id']} -> unknown check {name}")

    rules = {r["id"] for r in claims["scope_rules"]}
    issues = {k["id"] for k in claims["known_issues"]}
    cited = set()
    for claim in claims["claims"]:
        for ref in claim.get("support", []) + claim.get("contra", []) + claim.get("planned", []):
            ev_id = ref if isinstance(ref, str) else ref["evidence"]
            cited.add(ev_id)
            if ev_id not in ev_by_id:
                errors.append(f"{claim['id']} cites unknown evidence {ev_id}")
            if isinstance(ref, dict) and ref.get("governed_by") and ref["governed_by"] not in rules:
                errors.append(f"{claim['id']} -> unknown scope rule {ref['governed_by']}")
        for rule in claim.get("governed_by", []):
            if rule not in rules:
                errors.append(f"{claim['id']} -> unknown scope rule {rule}")
        for ki in claim.get("stale_mentions", []):
            if ki not in issues:
                errors.append(f"{claim['id']} -> unknown known issue {ki}")
        for sel in claim.get("results", []):
            if not select_rows(results["results"], sel):
                errors.append(f"{claim['id']} result selector matches nothing: {sel}")
        if claim["status"] != "open" and not claim.get("support"):
            errors.append(f"{claim['id']} has status {claim['status']} but no support")
    for ev_id in ev_by_id:
        if ev_id not in cited:
            warnings.append(f"evidence {ev_id} is not cited by any claim")
    for cc in claims.get("count_checks", []):
        if "登记派生" in cc.get("text", "") and not cc.get("derived_by"):
            warnings.append(f"{cc['id']} text says 登记派生 but has no derived_by")

    tmp_links = 0
    for md in (REPO / "docs/calibration").rglob("*.md"):
        if "registry" in md.parts or "evidence" in md.parts:
            continue
        tmp_links += len(re.findall(r"\]\((?:\.\./)+tmp/", md.read_text(encoding="utf-8")))

    # versioned evidence copies must stay byte-identical to what the manifest recorded
    manifest = REPO / "docs/calibration/evidence/MANIFEST.json"
    evidence_files = 0
    if manifest.is_file():
        for item in json.loads(manifest.read_text(encoding="utf-8")):
            path = manifest.parent / item["path"]
            evidence_files += 1
            if not path.is_file():
                errors.append(f"evidence copy missing: {item['path']}")
            elif hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                errors.append(f"evidence copy changed since copied: {item['path']}")
    return errors, warnings, {"markdown_links_into_unversioned_tmp": tmp_links, "evidence_files": evidence_files}


def as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def select_rows(rows, selector):
    return [r for r in rows if all(same(r.get(k), v) for k, v in selector.items())]


def generated_tables(evidence):
    """Machine-written tables an experiment links as its readable table, per evidence ID."""
    return {ev["id"]: {t["path"] for t in ev.get("generated_tables", [])} for ev in evidence}


# ---------------------------------------------------------------- V2

def check_numbers(results, evidence):
    checks = results["checks"]
    generated = generated_tables(evidence)
    report = []
    for row in results["results"]:
        names = as_list(row.get("check"))
        reported = {k: str(v) for k, v in (row.get("reported") or {}).items()}
        entry = {"id": row["id"], "fields": {}, "source": {}, "problems": []}
        if not names:
            entry["status"] = "unverified_report_only"
            report.append(entry)
            continue
        for name in names:
            spec = checks[name]
            try:
                record, problem = select_record(spec, row)
            except KeyError as exc:
                record, problem = None, str(exc)
            if problem:
                entry["problems"].append(f"{name}: {problem}")
                continue
            for field, field_spec in spec["fields"].items():
                try:
                    value = source_value(record, field_spec, field)
                except KeyError as exc:
                    if field in reported:
                        entry["problems"].append(f"{name}.{field}: column {exc} missing")
                    continue
                entry["source"][field] = value
                if field in reported:
                    entry["fields"][field] = {"reported": reported[field], "source": value,
                                              "ok": compare(reported[field], value)}
        for name, expr in (row.get("derive") or {}).items():
            try:
                value = float(eval(expr, {"__builtins__": {}}, dict(entry["source"])))
            except Exception as exc:  # noqa: BLE001 - report any bad expression as a source problem
                entry["problems"].append(f"derive {name}: {exc}")
                continue
            entry["source"][name] = value
            if name in reported:
                entry["fields"][name] = {"reported": reported[name], "source": value,
                                         "ok": compare(reported[name], value), "derived": expr}
        missing = set(reported) - set(entry["fields"])
        if missing:
            entry["problems"].append(f"reported fields without a source mapping: {sorted(missing)}")
        if entry["problems"]:
            entry["status"] = "source_problem"
        elif any(f["ok"] is False for f in entry["fields"].values()):
            entry["status"] = "mismatch"
        elif any(f["ok"] == "rounding" for f in entry["fields"].values()):
            entry["status"] = "verified_double_rounding"
        elif entry["fields"] and row.get("report_table") in generated.get(row["evidence"], set()):
            # values copied from a generated table: confirms the generator, not a human transcription
            entry["status"] = "verified_generated_table"
        elif entry["fields"]:
            entry["status"] = "verified"
        else:
            entry["status"] = "source_only"
        report.append(entry)
    return report


# ---------------------------------------------------------------- V3

def check_known_issues(claims):
    out = []
    for issue in claims["known_issues"]:
        text = resolve_recorded_path(issue["file"]).read_text(encoding="utf-8")
        if "present_pattern" in issue:
            hits = text.count(issue["present_pattern"])
            state = "open" if hits else "resolved"
        else:
            hits = text.count(issue["absent_pattern"])
            state = "resolved" if hits else "open"
        out.append({"id": issue["id"], "title": issue["title"], "file": issue["file"], "state": state, "hits": hits})
    return out


# ---------------------------------------------------------------- V4 / V5

def row_values(row, v2_by_id):
    values = {}
    for key, text in (row.get("reported") or {}).items():
        parsed = parse_reported(text)
        if parsed and parsed[0] == parsed[1]:
            values[key] = parsed[0]
    for key, value in v2_by_id.get(row["id"], {}).get("source", {}).items():
        if isinstance(value, float):
            values[key] = value
    return values


def outcome(values, metric=None):
    if metric == "t_objective":
        if not all(k in values for k in ("z_pix", "z_3d", "rp_pix", "rp_3d")):
            return "n/a"
        z_better, px_better = values["z_3d"] < values["z_pix"], values["rp_3d"] < values["rp_pix"]
        return {(True, False): "取舍", (True, True): "双改善", (False, True): "反向取舍", (False, False): "双变差"}[(z_better, px_better)]
    if metric == "candidate_vs_ideal":
        delta = values.get("delta")
        return "n/a" if delta is None else ("Δ<0" if delta < 0 else "Δ≥0")
    if metric == "error_modes":
        slope = values.get("slope")
        return "n/a" if slope is None else ("斜率−" if slope < 0 else "斜率+")
    raw, field, p = values.get("raw"), values.get("field"), values.get("p")
    if raw is None or field is None:
        return "n/a"
    if p is None:
        return "↓" if field < raw else "↑"
    if p >= 0.05:
        return "ns"
    return "+" if field < raw else "−"


def paired_p(row, rows_by_id, v2_by_id):
    if row["id"].startswith("R-C37-i5-"):
        sibling = rows_by_id.get("R-C37-paired-" + row["key"])
        if sibling:
            return row_values(sibling, v2_by_id).get("p")
    return None


def binding(ds):
    mla = ds.get("mla") or {}
    camera = ds.get("camera") or {}
    grade = mla.get("grade", "unknown")
    return mla.get("id") or "unknown", camera.get("id") or "unknown", grade


def hardware_coverage(claims, results, datasets, v2_by_id):
    ds_by_id = {d["id"]: d for d in datasets}
    rows = results["results"]
    rows_by_id = {r["id"]: r for r in rows}
    rule_members = {d: r["id"] for r in claims["scope_rules"] for d in r["applies_to"]}
    coverage, scope_hits = {}, defaultdict(list)
    for claim in claims["claims"]:
        groups = defaultdict(lambda: defaultdict(list))
        for sel in claim.get("results", []):
            for row in select_rows(rows, sel):
                values = row_values(row, v2_by_id)
                if "p" not in values:
                    p = paired_p(row, rows_by_id, v2_by_id)
                    if p is not None:
                        values["p"] = p
                result = outcome(values, row.get("metric"))
                if not row.get("dataset"):
                    groups["aggregate"][result].append(row["id"])
                    continue
                ds = ds_by_id[row["dataset"]]
                mla, _, grade = binding(ds)
                rule = rule_members.get(row["dataset"])
                if rule:
                    scope_hits[rule].append({"claim": claim["id"], "row": row["id"], "outcome": result})
                groups[mla][result].append(row["dataset"] + (f"[{rule}]" if rule else ""))
        coverage[claim["id"]] = {mla: {k: {"rows": len(v), "datasets": sorted(set(v))} for k, v in res.items()}
                                 for mla, res in groups.items()}
    return coverage, dict(scope_hits)


def row_all_values(row, v2_by_id):
    values = dict(row_values(row, v2_by_id))
    for key, value in v2_by_id.get(row["id"], {}).get("source", {}).items():
        values.setdefault(key, value)
    return values


def _operand(token, values):
    if isinstance(token, str) and token in values:
        return values[token]
    if isinstance(token, str):
        try:
            return float(token)
        except ValueError:
            return token
    return token


def _holds(pred, values):
    left, op, right = pred
    if values.get(left) is None:
        return False
    a, b = values[left], _operand(right, values)
    if b is None:
        return False
    if op in ("==", "!="):
        eq = same(a, b) or (str(a).lower() == str(b).lower())
        return eq if op == "==" else not eq
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "abs>": abs(a) > b, "abs<": abs(a) < b}[op]


def check_counts(claims, results, v2_by_id):
    """Re-derive headline counts such as '20/22' from the registered rows."""
    out = []
    for cc in claims.get("count_checks", []):
        rows = select_rows(results["results"], cc["rows"])

        def env(r):  # row attributes (dataset, key, ...) overlaid by reported/source values
            return {**{k: v for k, v in r.items() if not isinstance(v, (dict, list))}, **row_all_values(r, v2_by_id)}

        pool = [r for r in rows if all(_holds(p, env(r)) for p in cc.get("where", []))]
        hits = [r for r in pool if all(_holds(p, env(r)) for p in cc["numerator"])]
        computed = f"{len(hits)}/{len(pool)}"
        if cc.get("sum_fields"):
            # Frame coverage must sum per-batch counts, not count qualifying batches.
            fields = cc["sum_fields"]
            n = sum(float(env(r)[fields["numerator"]]) for r in hits)
            d = sum(float(env(r)[fields["denominator"]]) for r in pool)
            computed = f"{n:g}/{d:g}"
        if cc.get("group_by"):
            # count groups (e.g. candidates) whose rows ALL satisfy the numerator
            groups = defaultdict(list)
            for r in pool:
                groups[tuple(str(r.get(k)) for k in cc["group_by"])].append(r)
            good = [g for g, members in groups.items() if all(m in hits for m in members)]
            computed = f"{len(good)}/{len(groups)}"
            hits = [m for g in good for m in groups[g]]
        out.append({"id": cc["id"], "claim": cc["claim"], "text": cc["text"], "reported": cc["reported"],
                    "computed": computed, "ok": computed == cc["reported"],
                    "numerator_datasets": sorted(r["dataset"] or r["id"] for r in hits)})
    return out


def lens_fingerprint(hw, datasets, results, v2_by_id):
    """X-02: effective main-lens image distance from the reference K focal length.

    F_eff = fx / scale × pitch, where scale = K-domain width / MLA lattice width.  The
    K domain is taken to be the registered stack domain only when the K principal
    point lies within ±25% of that domain's centre; otherwise the row is left open.
    """
    cams = {c["id"]: c for c in hw["cameras"]}
    mlas = {m["id"]: m for m in hw["mlas"]}
    lenses = {l["id"]: l for l in hw["lenses"]}
    ds_by_id = {d["id"]: d for d in datasets}
    out = []
    for row in select_rows(results["results"], {"evidence": "E18", "metric": "error_modes"}):
        src = v2_by_id[row["id"]]["source"]
        ds = ds_by_id[row["dataset"]]
        fx, pp = src.get("fx"), src.get("pp")
        item = {"dataset": row["dataset"], "fx": fx, "domain": None, "scale": None, "F_eff_mm": None,
                "bound_lens_mm": None, "lens_grade": (ds.get("lens") or {}).get("grade", "unknown"), "note": ""}
        lens = ds.get("lens") or {}
        if lens.get("id"):
            item["bound_lens_mm"] = lenses[lens["id"]]["focal_mm"]
        elif lens.get("nominal_focal_mm"):
            item["bound_lens_mm"] = lens["nominal_focal_mm"]
        mla_id, cam_id = (ds.get("mla") or {}).get("id"), (ds.get("camera") or {}).get("id")
        shape = (ds.get("stack") or {}).get("shape")
        if not (mla_id and cam_id and shape and fx and isinstance(pp, str)):
            item["note"] = "K域或硬件未知"
            out.append(item)
            continue
        ppx, ppy = [float(v) for v in re.findall(NUM, pp)[:2]]
        height, width = shape
        if abs(ppx - width / 2) > 0.25 * width or abs(ppy - height / 2) > 0.25 * height:
            item["note"] = f"主点({ppx:.0f},{ppy:.0f})不在{width}×{height}栈域中心±25%内"
            out.append(item)
            continue
        mla, cam = mlas[mla_id], cams[cam_id]
        scale = round(width / mla["lattice_wh"][0])
        pitch_um = mla["pitch_raw_px"] * cam["pixel_um"]
        item.update(domain=f"{width}×{height}", scale=scale, F_eff_mm=round(fx / scale * pitch_um / 1000.0, 1))
        out.append(item)
    return out


# ---------------------------------------------------------------- X-01

def nominal_check(hw, datasets, results, v2_by_id):
    """Measured disparity coefficient A vs. paraxial plenoptic-1.0 prediction.

    A_step = v² · p / (pitch · f_MLA) in sub-view px·mm per angular step, with the
    main-lens image distance v = F·Z0/(Z0−F).  Z0 = −A/C from the fitted curve when a
    fit row exists; otherwise v = F (infinity focus) and the correction is left blank.
    """
    cams = {c["id"]: c for c in hw["cameras"]}
    mlas = {m["id"]: m for m in hw["mlas"]}
    lenses = {l["id"]: l for l in hw["lenses"]}
    ds_by_id = {d["id"]: d for d in datasets}
    fits = {r["dataset"]: v2_by_id[r["id"]]["source"] for r in select_rows(results["results"], {"metric": "curve_fit_fold_mean"})}
    rows = []

    def geometry(ds):
        cam = cams[ds["camera"]["id"]]
        mla = mlas[ds["mla"]["id"]]
        lens = lenses[ds["lens"]["id"]]
        # Spatial sampling pitch on the sensor: measured lattice period when known (as M09 does).
        pitch_um = mla["pitch_raw_px"] * cam["pixel_um"] if mla.get("pitch_raw_px") else mla["pitch_um"]
        if mla.get("focal_um"):
            f_mla, basis = mla["focal_um"], f"{mla['spec_grade']}"
        else:
            f_mla, basis = lens["f_number"] * pitch_um, "assumed: MLA F-number = main-lens F-number"
        return cam["pixel_um"], pitch_um, lens["focal_mm"], lens.get("f_number"), f_mla, basis

    def entry(label, ds, a_abs, reported):
        p_um, pitch_um, focal, f_number, f_mla, basis = geometry(ds)
        a_inf = focal ** 2 * p_um / (pitch_um * f_mla) * 1000.0
        out = {"dataset": label, "focal_mm": focal, "f_number": f_number, "pitch_um": round(pitch_um, 3),
               "f_mla_um": round(f_mla, 2), "f_mla_basis": basis,
               "A_measured_px_mm_per_step": round(a_abs, 1), "A_reported": reported,
               "implied_f_mla_um": round(focal ** 2 * p_um / (pitch_um * a_abs) * 1000.0, 1),
               "measured_over_nominal_infinity": round(a_abs / a_inf, 3),
               "Z0_mm": None, "measured_over_nominal_focused": None}
        fit = fits.get(ds["id"])
        if fit:
            z0 = -fit["A_fit"] / fit["C_fit"]
            out["Z0_mm"] = round(z0)
            out["measured_over_nominal_focused"] = round(a_abs / (a_inf * (z0 / (z0 - focal)) ** 2), 3)
        return out

    for row in select_rows(results["results"], {"evidence": "E20"}):
        ds = ds_by_id[row["dataset"]]
        rows.append(entry(row["dataset"], ds, abs(v2_by_id[row["id"]]["source"]["A"]), row["reported"]["A"]))
    for row in select_rows(results["results"], {"evidence": "M09"}):
        ds = ds_by_id[row["dataset"]]
        slope = abs(v2_by_id[row["id"]]["source"]["slope"])
        a_abs = slope / (2 * int(row["radius"])) * 1000.0
        rows.append(entry(f"{row['dataset']} ±{row['radius']} {row['axis']}", ds, a_abs, row["reported"]["slope"]))
    by_ds = {r["dataset"]: r for r in rows}
    scaling = []
    for hi, lo in [("DS-20251222", "DS-20260526_2"), ("DS-20260526_2", "DS-20260526")]:
        if hi in by_ds and lo in by_ds:
            a, b = by_ds[hi], by_ds[lo]
            focused = None
            if a["Z0_mm"] and b["Z0_mm"]:
                va = a["focal_mm"] * a["Z0_mm"] / (a["Z0_mm"] - a["focal_mm"])
                vb = b["focal_mm"] * b["Z0_mm"] / (b["Z0_mm"] - b["focal_mm"])
                focused = round((va / vb) ** 2, 3)
            scaling.append({"pair": f"{hi[3:]}/{lo[3:]}",
                            "measured_A_ratio": round(a["A_measured_px_mm_per_step"] / b["A_measured_px_mm_per_step"], 3),
                            "focal_squared_ratio": round((a["focal_mm"] / b["focal_mm"]) ** 2, 3),
                            "image_distance_squared_ratio": focused})
    return rows, scaling


# ---------------------------------------------------------------- views

GEN = "> 由 `scripts/calibration_validation/registry_check.py` 生成，勿手改；修改请编辑上级目录的 YAML 后重跑。\n"


def fmt(value, digits=2):
    if value is None:
        return ""
    if isinstance(value, float):
        if value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
            return f"{value:.1e}"
        return f"{value:.{digits}f}"
    return str(value)


def cell(values, with_p=True, digits=2):
    if "raw" not in values or "field" not in values:
        return "—"
    text = f"{fmt(values['raw'], digits)}→{fmt(values['field'], digits)}"
    if with_p and values.get("wins") is not None and values.get("n") is not None:
        text += f" ({int(values['wins'])}/{int(values['n'])})"
    mark = outcome(values)
    return f"{text} **{mark}**" if mark in "+−" else f"{text} {mark}"


def write_views(hw, datasets, evidence, results, claims, v1, v2, v3, coverage, scope_hits, nominal,
                counts=(), fingerprint=()):
    VIEWS.mkdir(parents=True, exist_ok=True)
    v2_by_id = {e["id"]: e for e in v2}
    rows = results["results"]
    rows_by_id = {r["id"]: r for r in rows}
    ds_by_id = {d["id"]: d for d in datasets}
    rule_members = {d: r["id"] for r in claims["scope_rules"] for d in r["applies_to"]}

    def vals(rid):
        row = rows_by_id.get(rid)
        if not row:
            return {}
        values = row_values(row, v2_by_id)
        if "p" not in values:
            p = paired_p(row, rows_by_id, v2_by_id)
            if p is not None:
                values["p"] = p
        return values

    # --- cross-hardware spatial field matrix
    groups = defaultdict(list)
    for ds in datasets:
        if any(r["dataset"] == ds["id"] and r["evidence"] in {"E25", "E28", "E43"} for r in rows):
            groups[binding(ds)[0]].append(ds)
    lines = ["# 空间标定收益 × 硬件绑定（SF簇）", "", GEN,
             "格式 `raw→field (胜帧/总帧) 结论`；**+**＝field更好且名义帧级p<0.05，**−**＝显著变差，ns＝未检出差异，↓/↑＝无检验只有方向。",
             "各列协议、观察器与参考不同，不能横向排名；数值优先取已核对的源值。绑定等级：user_confirmed/file_verified＝已绑定，fingerprint＝仅格点尺寸指纹。",
             ""]
    order = ["MLA-65MP-9x9", "MLA-20MP-9x9", "MLA-MER3-7x7", "unknown"]
    for mla in sorted(groups, key=lambda m: order.index(m) if m in order else 99):
        lines += [f"## {mla}", "",
                  "| 批次 | 相机/MLA/镜头绑定 | E25 LK13 interleaved5 | E25 LK13 depth3 | 旧37角点 interleaved5 | E43 index5 | E43 depth3 | E43 fov3 | E28 会话 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for ds in sorted(groups[mla], key=lambda d: d["id"]):
            key = ds["id"][3:]
            lens = ds.get("lens") or {}
            lens_text = lens.get("id") or (f"{lens['nominal_focal_mm']}mm?" if lens.get("nominal_focal_mm") else "?")
            bind = f"{ds['camera']['grade']}/{ds['mla']['grade']}/{lens_text}({lens.get('grade', 'unknown')})"
            name = ds["id"] + (f" `{rule_members[ds['id']]}`" if ds["id"] in rule_members else "")
            e28 = next((r for r in rows if r["evidence"] == "E28" and r["dataset"] == ds["id"]
                        and r.get("protocol") == "interleaved5"), None)
            lines.append("| " + " | ".join([
                name, bind,
                cell(vals(f"R-E25-i5-{key}")), cell(vals(f"R-E25-d3-{key}")),
                cell(vals(f"R-C37-i5-{key}")),
                cell(vals(f"R-E43-index5-{key}")), cell(vals(f"R-E43-depth3-{key}")), cell(vals(f"R-E43-fov3-{key}")),
                cell(vals(e28["id"])) if e28 else "—"]) + " |")
        lines.append("")
    lines += ["## 读法", "",
              "- 正向结果全部落在 `MLA-65MP-9x9` 组；其中只有1031/1222/0526/0526_2四批为用户确认绑定，其余为格点指纹。",
              "- `MLA-20MP-9x9` 组是试点范围内唯一另一相机本体（配置记录＋格点指纹），两批均受 SR-01 约束；见 SF-11 与 SR-01 的 confound 字段。",
              "- `MLA-MER3-7x7` 尚无空间校正结果（SF-11 的首个可判别对象）。", ""]
    (VIEWS / "cross_hardware_spatial_field.md").write_text("\n".join(lines), encoding="utf-8")

    # --- transfer matrix (E28)
    sessions = ["ubuntu_0703", "ubuntu_0704", "ubuntu_0709", "ubuntu_0811_refocus", "ubuntu_0916"]
    labels = {"ubuntu_0703": "0703 (50mm?)", "ubuntu_0704": "0704 (50mm?)", "ubuntu_0709": "0709 (50mm?)",
              "ubuntu_0811_refocus": "0811 refocus", "ubuntu_0916": "0916 (105mm)"}
    lines = ["# 跨会话参数迁移矩阵（E28）", "", GEN,
             "行＝源会话，列＝目标会话。格内为目标测试帧MAE（mm）与名义帧级p；对角线为目标自拟field。镜头标注来自datasets.yaml（50mm为historical_config）。", ""]
    for proto, title in [("field_only_target_ac", "仅迁移field，目标训练折重拟A/C"), ("package_frozen", "field＋A/C整包冻结")]:
        lines += [f"## {title}", "", "| 源 \\ 目标 | " + " | ".join(labels[s] for s in sessions) + " |",
                  "|---|" + "---|" * len(sessions)]
        for src in sessions:
            cells = []
            for tgt in sessions:
                if src == tgt:
                    own = vals(f"R-E28-{tgt}")
                    cells.append(f"自拟 {fmt(own.get('field'))}" if proto == "field_only_target_ac" else "—")
                    continue
                v = vals(f"R-E28-{'fo' if proto == 'field_only_target_ac' else 'pk'}-{src[7:]}-{tgt[7:]}")
                cells.append(f"{fmt(v.get('raw'), 1)}→{fmt(v.get('field'), 1)} p={fmt(v.get('p'), 3)}" if v else "")
            lines.append(f"| {labels[src]} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["读法：整包冻结在七月三个会话之间部分可用，跨0811 refocus约70mm、跨0916（105mm）约1m误差；仅迁移field时指向0916的方向最弱。",
              "对应“改变什么需要重做什么”：换镜头/重新对焦后A/C必须在目标重拟；field的可迁移成分存在但弱于目标自拟。", ""]
    (VIEWS / "transfer_matrix.md").write_text("\n".join(lines), encoding="utf-8")

    # --- nominal model check
    rows_n, scaling = nominal
    lines = ["# X-01 名义光场模型的距离系数核对", "", GEN,
             "名义模型（近轴标准光场1.0）：A_step = v²·p/(pitch·f_MLA)，单位为子视图px·mm每角域步；v为主镜头像距。",
             "“无穷远”列取v=F；“对焦修正”列取v=F·Z0/(Z0−F)，Z0=−A/C取自同族prefield曲线五折均值（零视差距离）。",
             "实测A：E20为5折均值，MER3为中心十字斜率/步数。f_MLA依据见列；6500万9×9为用户确认的F/2.8设计值，小面阵为假设。", "",
             r"| 数据 | 主镜头mm | 节距µm | f_MLA µm（依据） | 实测\|A\| | 报告值 | 隐含f_MLA µm | 实测/名义（无穷远） | Z0 mm | 实测/名义（对焦修正） |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows_n:
        lines.append(f"| {r['dataset']} | {r['focal_mm']} | {r['pitch_um']} | {r['f_mla_um']}（{r['f_mla_basis']}） | "
                     f"{r['A_measured_px_mm_per_step']} | {r['A_reported']} | {r['implied_f_mla_um']} | "
                     f"{r['measured_over_nominal_infinity']} | {fmt(r['Z0_mm'])} | {fmt(r['measured_over_nominal_focused'], 3)} |")
    lines += ["", "同一MLA换镜头的标度检查（与MLA焦距无关）：", "",
              "| 对 | 实测A比 | F²比 | 像距²比（对焦修正） |", "|---|---:|---:|---:|"]
    for s in scaling:
        lines.append(f"| {s['pair']} | {s['measured_A_ratio']} | {s['focal_squared_ratio']} | {fmt(s['image_distance_squared_ratio'], 3)} |")
    lines += ["", "MER3尚无拟合曲线Z0；棋盘距离0.65–1.35m内对焦修正因子约1.04–1.08，不改变其比例的量级。",
              "假设与边界见 claims.yaml X-01。该表只检验名义模型的一阶量级，不认证任何硬件参数。", ""]
    (VIEWS / "cross_hardware_nominal.md").write_text("\n".join(lines), encoding="utf-8")

    # --- reference chain by hardware (RC cluster)
    fp_by_ds = {f["dataset"]: f for f in fingerprint}
    groups = defaultdict(list)
    for ds in datasets:
        if any(r["dataset"] == ds["id"] and r["evidence"] in {"E05", "E18"} for r in rows):
            groups[binding(ds)[0]].append(ds)
    lines = ["# 参考链 × 硬件绑定（RC簇）", "", GEN,
             "E05：同一K/D与配对下像素目标→三维目标的PnP–SL轴向Z MAE与SL→LF重投影中位数；“取舍”＝Z变小而像素变大。",
             "E18：留出帧整板偏差对SL深度的描述性斜率，括号内为存量K版本；份额为共同均值/帧间方差占总MSE。",
             "F_eff：X-02由参考K的fx推得的有效主镜头像距（mm），只在K域可由主点确认时给出。`SR-02`名义尺度冲突、`SR-03`仅固定K诊断。", ""]
    for mla in sorted(groups, key=lambda m: order.index(m) if m in order else 99):
        lines += [f"## {mla}", "",
                  "| 批次 | 资格 | 镜头（等级） | F_eff mm | 名义/SL格距 mm | Z MAE 像素→三维 | 重投影 像素→三维 | 目标取舍 | 趋势 mm/m（存量K） | 共同/帧间 |",
                  "|---|---|---|---:|---|---|---|---|---|---|"]
        for ds in sorted(groups[mla], key=lambda d: d["id"]):
            key = ds["id"][3:]
            e5, e18 = vals(f"R-E05-{key}"), vals(f"R-E18-{key}")
            e5_all = row_all_values(rows_by_id[f"R-E05-{key}"], v2_by_id) if f"R-E05-{key}" in rows_by_id else {}
            rule = rule_members.get(ds["id"], "")
            lens = ds.get("lens") or {}
            lens_text = lens.get("id") or (f"{lens['nominal_focal_mm']}mm?" if lens.get("nominal_focal_mm") else "?")
            fp = fp_by_ds.get(ds["id"], {})
            pitch = f"{fmt(e5.get('nominal'), 0)}/{fmt(e5.get('sl_pitch'), 3)}" if e5 else "—"
            zcell = f"{fmt(e5.get('z_pix'), 2)}→{fmt(e5.get('z_3d'), 2)}" if e5 else "—"
            rcell = f"{fmt(e5.get('rp_pix'), 3)}→{fmt(e5.get('rp_3d'), 3)}" if e5 else "—"
            trade = outcome(e5, "t_objective") if e5 else "—"
            if e5_all.get("kd_mode") and e5_all["kd_mode"] != "train_radial2":
                trade += "（固定K）"
            stored = fmt(e18.get("stored_slope"), 1) or "n/a"
            slope = f"{fmt(e18.get('slope'), 1)}（{stored}）" if "slope" in e18 else "—"
            share = f"{fmt(e18.get('common'), 2)}/{fmt(e18.get('interframe'), 2)}" if "common" in e18 else "—"
            name = ds["id"] + (f" `{rule}`" if rule else "")
            lines.append(f"| {name} | {ds.get('qualification', '')} | {lens_text}（{lens.get('grade', 'unknown')}） | "
                         f"{fmt(fp.get('F_eff_mm'), 1)} | {pitch} | {zcell} | {rcell} | {trade} | {slope} | {share} |")
        lines.append("")
    if counts:
        lines += ["## 头条计数复核", "", "| ID | 结论 | 报告 | 由登记重算 | 一致 |", "|---|---|---|---|---|"]
        for c in counts:
            lines.append(f"| {c['id']} | {c['text']} | {c['reported']} | {c['computed']} | {'是' if c['ok'] else '**否**'} |")
        lines.append("")
    (VIEWS / "reference_chain_by_hardware.md").write_text("\n".join(lines), encoding="utf-8")

    # --- lens fingerprint (X-02)
    lines = ["# X-02 由参考K的fx推得的主镜头有效像距", "", GEN,
             "F_eff = fx ÷ 尺度 × 微透镜节距；尺度 = K域宽 ÷ 微透镜格宽（1或3）。K域只在K主点落在登记栈域中心±25%内时采用；否则留空。",
             "F_eff是像距（≥焦距，对焦越近越大），不是镜头型号；只作未绑定批次的镜头类别线索。", "",
             "| 批次 | fx px | K域 | 尺度 | F_eff mm | 已登记镜头 mm（等级） | 备注 |", "|---|---:|---|---:|---:|---|---|"]
    for f in sorted(fingerprint, key=lambda x: x["dataset"]):
        lines.append(f"| {f['dataset']} | {fmt(f['fx'], 0)} | {f['domain'] or ''} | {f['scale'] or ''} | {fmt(f['F_eff_mm'], 1)} | "
                     f"{f['bound_lens_mm'] or '?'}（{f['lens_grade']}） | {f['note']} |")
    lines.append("")
    (VIEWS / "lens_fingerprint.md").write_text("\n".join(lines), encoding="utf-8")

    # --- frontend candidates (FE cluster)
    batches = ["DS-20251031", "DS-20251222", "DS-20260524", "DS-20260526", "DS-20260526_2"]
    lens_ids = {l["id"]: l for l in hw["lenses"]}

    def batch_label(ds_id):
        ds = ds_by_id[ds_id]
        lens = (ds.get("lens") or {}).get("id")
        focal = f"{lens_ids[lens]['focal_mm']}mm" if lens else "?"
        white = (ds.get("white") or {}).get("source")
        mirror = "镜面" if (ds.get("optics") or {}).get("mirror") is True else ""
        return f"{ds_id[3:]}（{focal}{mirror}{'，White借' + white[3:] if white else ''}）"

    lines = ["# MLA中心候选 × 批次（FE簇）", "", GEN,
             "Δ = 候选 − 现役ideal 的帧等权MAE（mm），负值为候选更好；同一实验内全候选共同支持（all_candidates_common）。",
             "各实验观察器与协议见E40–E44；跨实验的现役值略有不同（共同支持不同），只在实验内比较。", ""]
    for set_type, state, title in [("checker", "field", "棋盘留出，曲线＋二维field"), ("real", "field", "未拟合场景，曲线＋二维field"),
                                   ("checker", "curve", "棋盘留出，仅曲线")]:
        cand = [r for r in rows if r.get("metric") == "candidate_vs_ideal" and r.get("set_type") == set_type and r.get("state") == state]
        if not cand:
            continue
        lines += [f"## {title}", "", "| 实验 | 候选 | " + " | ".join(batch_label(b) for b in batches) + " | 优于现役批数 |",
                  "|---|---|" + "---:|" * len(batches) + "---:|"]
        inc = [r for r in rows if r.get("metric") == "frontend_incumbent" and r.get("set_type") == set_type and r.get("state") == state]
        for ev in sorted({r["evidence"] for r in inc}):
            cells = [fmt(vals(f"R-{ev}-{set_type}-{state}-ideal_current-{b[3:]}").get("mae"), 3) for b in batches]
            lines.append(f"| {ev} | 现役ideal（MAE） | " + " | ".join(cells) + " | — |")
        per_batch = defaultdict(int)
        groups = defaultdict(dict)
        for r in cand:
            groups[(r["evidence"], r["variant"])][r["dataset"]] = vals(r["id"]).get("delta")
        for (ev, variant), deltas in sorted(groups.items()):
            wins = sum(1 for b in batches if deltas.get(b) is not None and deltas[b] < 0)
            for b in batches:
                if deltas.get(b) is not None and deltas[b] < 0:
                    per_batch[b] += 1
            cells = [(f"**{deltas[b]:+.3f}**" if deltas.get(b) is not None and deltas[b] < 0 else
                      (f"{deltas[b]:+.3f}" if deltas.get(b) is not None else "")) for b in batches]
            lines.append(f"| {ev} | {variant} | " + " | ".join(cells) + f" | {wins}/5 |")
        lines.append("| | 候选优于现役的个数 | " + " | ".join(f"{per_batch[b]}/{len(groups)}" for b in batches) + " | |")
        lines.append("")
    lines += ["## White响应、坏点与镜头（FE-06/FE-08）", "",
              "| 批次 | 镜头 | 四角/中心White响应（E26） | sensor坏点ppm（E26） | 被标像素落在低响应区比例（E47） |", "|---|---|---:|---:|---:|"]
    for b in ["DS-20251222", "DS-20260526_2", "DS-20260526", "DS-20260524", "DS-20260319"]:
        e26, e47 = vals(f"R-E26-asset-{b[3:]}"), vals(f"R-E47-{b[3:]}")
        lens = (ds_by_id[b].get("lens") or {})
        lens_text = lens.get("id") or (f"{lens.get('nominal_focal_mm')}mm?" if lens.get("nominal_focal_mm") else "?")
        lines.append(f"| {b} | {lens_text} | {fmt(e26.get('edge_over_center'), 3)} | {fmt(e26.get('ppm'), 2)} | {fmt(e47.get('frac_resp025'), 3)} |")
    fe_counts = [c for c in counts if c["id"].startswith("CC-FE")]
    if fe_counts:
        lines += ["", "## 计数复核", "", "| ID | 内容 | 报告 | 重算 | 一致 |", "|---|---|---|---|---|"]
        for c in fe_counts:
            lines.append(f"| {c['id']} | {c['text']} | {c['reported']} | {c['computed']} | {'是' if c['ok'] else '**否**'} |")
    lines.append("")
    (VIEWS / "frontend_candidates.md").write_text("\n".join(lines), encoding="utf-8")

    # --- texture trade-offs (TX cluster)
    tx_batches = ["20251031", "20251222", "20260524", "20260526", "20260526_2"]
    lines = ["# 纹理联合与区域留出 × 批次（TX簇）", "", GEN,
             "E38：场景/棋盘帧等权MAE（mm），无field → 角点XY场 → 联合λ=0.05；E46：free几何G与固定联合J.05及其帧级配对p；象限：curve→poly2。",
             "所有数值已由校验器对照源文件核对；p为名义帧级配对检验，未做多重校正。", ""]
    lines += ["## 场景与棋盘两端（E38 / E46）", "",
              "| 批次 | E38场景 raw→角点→联合 | E38棋盘 raw→角点→联合 | E46场景 G→J.05（p） | E46棋盘 G→J.05（p） |",
              "|---|---|---|---|---|"]
    for b in tx_batches:
        raw, cor, jnt = (vals(f"R-E38-{m}-{b}") for m in ("raw", "corner_xy", "combined_joint_w005"))
        g_r, j_r = vals(f"R-E46-real-free_geometry-{b}"), vals(f"R-E46-real-free_joint005-{b}")
        g_c, j_c = vals(f"R-E46-checker-free_geometry-{b}"), vals(f"R-E46-checker-free_joint005-{b}")
        p_r, p_c = vals(f"R-E46-paired-real-{b}"), vals(f"R-E46-paired-checker-{b}")
        rule = rule_members.get(f"DS-{b}", "")
        lines.append(f"| {b}{' `' + rule + '`' if rule else ''} | {fmt(raw.get('scene_mae'))}→{fmt(cor.get('scene_mae'))}→{fmt(jnt.get('scene_mae'))} | "
                     f"{fmt(raw.get('checker_mae'))}→{fmt(cor.get('checker_mae'))}→{fmt(jnt.get('checker_mae'))} | "
                     f"{fmt(g_r.get('mae'))}→{fmt(j_r.get('mae'))}（{fmt(p_r.get('p'), 3)}） | {fmt(g_c.get('mae'))}→{fmt(j_c.get('mae'))}（{fmt(p_c.get('p'), 3)}） |")
    lines += ["", "## 真正二维象限留出（E46，curve→poly2）", "", "| 批次 | TL | TR | BL | BR |", "|---|---|---|---|---|"]
    for b in tx_batches:
        cells = []
        for qd in ("TL", "TR", "BL", "BR"):
            v = vals(f"R-E46-quadrant-{qd}-{b}")
            cells.append(f"{fmt(v.get('raw'))}→{fmt(v.get('field'))}" if v else "无测试帧")
        lines.append(f"| {b} | " + " | ".join(cells) + " |")
    lines += ["", "## 原字符纹理板（E37，棋盘 / 纹理LK MAE mm）", "", "| 批次 | 无field | 标量角点场 | 二维角点场 | 纯光度 | 几何＋纹理联合 |", "|---|---|---|---|---|---|"]
    for b in ("20241013", "20241111", "20241126"):
        cells = []
        for m in ("raw", "corner_scalar", "corner_vector", "corner_texture", "corner_joint"):
            v = vals(f"R-E37-{m}-{b}")
            cells.append(f"{fmt(v.get('checker_mae'))} / {fmt(v.get('texture_lk_mae'))}")
        lines.append(f"| {b} | " + " | ".join(cells) + " |")
    tx_counts = [c for c in counts if c["id"].startswith("CC-TX")]
    if tx_counts:
        lines += ["", "## 计数复核", "", "| ID | 内容 | 报告 | 重算 | 一致 |", "|---|---|---|---|---|"]
        for c in tx_counts:
            lines.append(f"| {c['id']} | {c['text']} | {c['reported']} | {c['computed']} | {'是' if c['ok'] else '**否**'} |")
    lines.append("")
    (VIEWS / "texture_tradeoffs.md").write_text("\n".join(lines), encoding="utf-8")

    # --- model observers: policies retain their own coverage; paired LK rows use a stricter domain
    model_rows = select_rows(rows, {"evidence": "E30", "metric": "frame_mean_MAE_mm",
                                   "protocol": "interleaved5", "policy": "loader_saved",
                                   "train_ref": "pnp", "eval_ref": "pnp"})
    if model_rows:
        lines = ["# 模型观察器 × 硬件与命名强度政策（MO簇）", "", GEN,
                 "主表：PnP/PnP帧均MAE（mm），各政策内部raw/field共同域；两政策的正式比较见下方同点表。",
                 "†为尺度冲突或同观测参数分支，不计入主复现；fingerprint只表示尺寸一致。",
                 "", "| 批次 | MLA / 证据等级 | 原loader raw→field | 共同p99.9 raw→field | 原loader / p99.9的模型−LK9（field，同点mm） |",
                 "|---|---|---|---|---|"]
        for row in sorted(model_rows, key=lambda r: r["key"]):
            key = row["key"]
            mla, _, grade = binding(ds_by_id[row["dataset"]])
            p999 = vals(f"R-E30-interleaved5-stack_p999-{key}-pnp-pnp")
            delta = [vals(f"R-E30-lk-{policy}-dspace-{key}").get("delta")
                     for policy in ("loader_saved", "stack_p999")]
            lines.append(f"| {key}{' †' if row['diagnostic'] else ''} | {mla} / {grade} | "
                         f"{cell(vals(row['id']))} | {cell(p999) if p999 else '未请求'} | "
                         f"{fmt(delta[0])} / {fmt(delta[1]) if delta[1] is not None else '未请求'} |")
        lines += ["", "## 固定政策同点比较（PnP/PnP）", "",
                  "| 批次 | 状态 | 原loader | p99.9 | Δp99.9−原loader | 共同点/参考点 | 名义p |",
                  "|---|---|---|---|---|---|---|"]
        for row in select_rows(rows, {"evidence": "E30", "metric": "intensity_common_domain"}):
            v = vals(row["id"])
            lines.append(f"| {row['key']} | {row['state']} | {fmt(v['saved'])} | {fmt(v['p999'])} | "
                         f"{fmt(v['delta'])} | {int(v['points'])}/{int(v['requested_points'])} | {fmt(v['p'], 4)} |")
        lines += ["", "## 覆盖与派生计数", "", "| ID | 内容 | 报告/登记 | 重算 | 一致 |", "|---|---|---|---|---|"]
        for c in counts:
            if c["id"].startswith("CC-MO"):
                lines.append(f"| {c['id']} | {c['text']} | {c['reported']} | {c['computed']} | {'是' if c['ok'] else '**否**'} |")
        lines += ["", "E10（43帧）与E30（44帧）名册不同，汇总差异不是精度变化。模型−LK9比较的是完整处理链，不是网络结构。", ""]
        (VIEWS / "model_observers.md").write_text("\n".join(lines), encoding="utf-8")

    # --- forward curves and independent asset/coordinate identity
    curve_rows = select_rows(rows, {"evidence": "E32", "metric": "forward_curve_D_px_per_step",
                                   "source_observer": "LK_cross13", "ref": "pnp", "protocol": "interleaved5"})
    if curve_rows:
        lines = ["# 曲线误差、逆解覆盖与资产身份（CI簇）", "", GEN,
                 "每格：前向D误差（子视图px/角向步）raw→二次；名义p；二次曲线合法逆解覆盖。†为诊断支线。",
                 "无合法逆解的点留在分母里；只看剩余点的误差不能判定可部署。", "",
                 "| 批次 | MLA / 证据等级 | 交错五折 | 距离三组 |", "|---|---|---|---|"]
        for row in sorted(curve_rows, key=lambda r: r["key"]):
            mla, _, grade = binding(ds_by_id[row["dataset"]])
            cells = []
            for protocol in ("interleaved5", "depth3"):
                v = vals(f"R-E32-{row['key']}-{protocol}-LK_cross13-pnp")
                cells.append(f"{fmt(v['raw'],5)}→{fmt(v['quadratic'],5)}；p={fmt(v['p'],5)}；{100*v['inverse_fraction']:.2f}%")
            lines.append(f"| {row['key']}{'' if row['primary'] else ' †'} | {mla} / {grade} | " + " | ".join(cells) + " |")
        lines += ["", "## 指定源主板身份（E33）", "", "| 批次 | 已证源块 | 严格帧/名册 | 角点 | 未解尾部文件/行 |", "|---|---|---|---|---|"]
        for row in select_rows(rows, {"evidence": "E33", "metric": "source_identity"}):
            v = vals(row["id"])
            tail = "/".join(fmt(v.get(k),0) if v.get(k) is not None else "未报告"
                            for k in ("tail_files", "tail_rows"))
            lines.append(f"| {row['key']} | {int(v['blocks'])} | {int(v['frames'])}/{int(v['roster'])} | {int(v['corners'])} | {tail} |")
        lines += ["", "## Ubuntu二维坐标约定与姿态覆盖（E33）", "",
                  "| 会话 | 副本帧 | 姿态绑定帧 | 棋盘顺序 / pixel offset | 重投影中位px |", "|---|---|---|---|---|"]
        for row in select_rows(rows, {"evidence": "E33", "metric": "pixel_base_binding"}):
            v = row_all_values(row, v2_by_id)
            lines.append(f"| {row['key']} | {int(v['frames'])} | {int(v['pose_frames'])} | {v['order']} / {int(v['offset'])} | {fmt(v['reproj'],4)} |")
        v = vals("R-E33-ubuntu-total")
        lines += ["", f"副本共{int(v['frames'])}帧；姿态约定实际绑定{int(v['pose_frames'])}/{int(v['frames'])}（KI-10）。",
                  "24是资产版本数，不是独立采集；只覆盖9×9。", "",
                  "## 计数复核", "", "| ID | 内容 | 报告/登记 | 重算 | 一致 |", "|---|---|---|---|---|"]
        for c in counts:
            if c["id"].startswith("CC-CI"):
                lines.append(f"| {c['id']} | {c['text']} | {c['reported']} | {c['computed']} | {'是' if c['ok'] else '**否**'} |")
        lines.append("")
        (VIEWS / "curve_asset_identity.md").write_text("\n".join(lines), encoding="utf-8")

    # --- LF-only and other modalities: native units and observer domains stay separate
    angular_rows = select_rows(rows, {"evidence": "E31", "metric": "angular_set_median", "mode": "raw"})
    if angular_rows:
        lines = ["# LF-only、未绑定图域与其他模态（LM簇）", "", GEN,
                 "各表单位与参考不同，不跨表排名。型号确认不等于机身、对焦或安装确认。",
                 "", "## 内圈留目标视角轨迹（E31，native output px）", "",
                 "| 批次 / set | MLA / 等级 | 原强度 线性→二阶 | 归一强度 线性→二阶 |", "|---|---|---|---|"]
        for row in angular_rows:
            v = vals(row["id"])
            norm_row = next(r for r in rows if r["evidence"] == "E31" and r["metric"] == "angular_set_median"
                            and r["key"] == row["key"] and r["set"] == row["set"] and r["mode"] != "raw")
            norm = vals(norm_row["id"])
            mla, _, grade = binding(ds_by_id[row["dataset"]])
            lines.append(f"| {row['key']} / {row['set']} | {mla} / {grade} | {fmt(v['linear'],4)}→{fmt(v['quadratic'],4)} | {fmt(norm['linear'],4)}→{fmt(norm['quadratic'],4)} |")
        lines += ["", "## 未绑定二维图域（E34，各自拟合图域px）", "",
                  "| 协议数据ID | 选取/有效 | radial2 RMS / 条件留出RMS | fx LOO std pinhole / radial2 (%) |", "|---|---|---|---|"]
        for row in select_rows(rows, {"evidence": "E34", "metric": "2d_kd_stability"}):
            v = vals(row["id"])
            lines.append(f"| {row['dataset']} | {int(v['selected'])}/{int(v['valid'])} | {fmt(v['rms'],3)} / {fmt(v['held'],3)} | {fmt(v['fxcv0'],3)} / {fmt(v['fxcv1'],3)} |")
        lines += ["", "## 历史几何处理协议（E35，相对本协议参考mm）", "",
                  "| 协议 | raw→field | 胜帧/帧 | 共同/参考角点 |", "|---|---|---|---|"]
        for row in select_rows(rows, {"evidence": "E35", "metric": "field_protocol"}):
            v = vals(row["id"])
            lines.append(f"| {row['key']} | {fmt(v['raw'],3)}→{fmt(v['field'],3)} | {int(v['wins'])}/{int(v['n'])} | {int(v['common'])}/{int(v['reference'])} |")
        lines += ["", "89次协议帧只对应44个源路径；corrected协议K约束弱，冻结存量K只作诊断。", "",
                  "## LF–ToF保存数组与页面覆盖（E36）", "",
                  "| 子集 | 同stem对 | 有效深度帧中位(%) | 深度中位mm | raw / 归一共同点帧中位 |", "|---|---|---|---|---|"]
        for row in select_rows(rows, {"evidence": "E36", "metric": "tof_summary"}):
            v = vals(row["id"])
            lines.append(f"| {row['key']} | {int(v['measured'])}/{int(v['named'])} | {fmt(v['mid_pct'],3)} | {fmt(v['depth'],2)} | {int(v['raw'])} / {int(v['norm'])} |")
        lines += ["", "保存depth是已配准页输出，缺原生ToF K/T、同步与角域生成，不是独立公制真值。", "",
                  "## 覆盖、失败与计数", "", "| ID | 内容 | 报告/登记 | 重算 | 一致 |", "|---|---|---|---|---|"]
        for c in counts:
            if c["id"].startswith("CC-LM"):
                lines.append(f"| {c['id']} | {c['text']} | {c['reported']} | {c['computed']} | {'是' if c['ok'] else '**否**'} |")
        lines.append("")
        (VIEWS / "lf_other_modalities.md").write_text("\n".join(lines), encoding="utf-8")

    # --- claim cards
    ev_by_id = {e["id"]: e for e in evidence}
    lines = ["# 结论卡片", "", GEN]
    for claim in claims["claims"]:
        lines += [f"## {claim['id']} · {claim['status']}", "", f"**{claim['statement']}**", ""]
        scope = claim.get("scope")
        if scope:
            lines.append("- 范围：" + "；".join(f"{k}={v}" for k, v in scope.items()) if isinstance(scope, dict) else f"- 范围：{scope}")
        cov = coverage.get(claim["id"])
        if cov:
            parts = []
            for mla, res in cov.items():
                parts.append(f"{mla}: " + ", ".join(f"{k} {v['rows']}行/{len(v['datasets'])}批"
                                                     for k, v in sorted(res.items())))
            lines.append("- 硬件覆盖（按MLA，结局 行数/批数）：" + "；".join(parts))
        for label, key in [("支持", "support"), ("反例/限制", "contra")]:
            refs = claim.get(key) or []
            if refs:
                items = []
                for ref in refs:
                    ev_id = ref if isinstance(ref, str) else ref["evidence"]
                    report = ev_by_id[ev_id]["report"]
                    note = "" if isinstance(ref, str) else "：" + (ref.get("note") or ", ".join(ref.get("datasets", [])))
                    gov = "" if isinstance(ref, str) or not ref.get("governed_by") else f"（{ref['governed_by']}）"
                    items.append(f"[{ev_id}](../../{Path(report).relative_to('docs/calibration').as_posix()}){note}{gov}")
                lines.append(f"- {label}：" + "；".join(items))
        for key, label in [("basis", "依据"), ("boundary", "边界"), ("next", "下一步")]:
            if claim.get(key):
                lines.append(f"- {label}：{claim[key]}")
        if claim.get("governed_by"):
            lines.append(f"- 受范围规则约束：{', '.join(claim['governed_by'])}")
        for rev in claim.get("revisions", []):
            lines.append(f"- 修订 {rev['date']}：{rev['change']}")
        lines.append("")
    (VIEWS / "claims.md").write_text("\n".join(lines), encoding="utf-8")

    # --- validation summary
    errors, warnings, metrics = v1
    status_counts = defaultdict(int)
    for entry in v2:
        status_counts[entry["status"]] += 1
    lines = ["# 登记校验结果", "", GEN,
             f"- V1 结构：{len(errors)} 错误，{len(warnings)} 提示；docs/calibration 中指向未版本化 tmp/ 的链接 {metrics['markdown_links_into_unversioned_tmp']} 处；版本化证据副本 {metrics['evidence_files']} 个（逐个核对sha256）",
             "- V2 数值：" + "，".join(f"{k} {v}" for k, v in sorted(status_counts.items())),
             "- 头条计数：" + "，".join(f"{c['id']} {'一致' if c['ok'] else '不一致'}" for c in counts),
             "- V3 已登记文档问题：" + "，".join(f"{i['id']} {i['state']}" for i in v3), ""]
    if errors:
        lines += ["## V1 错误", ""] + [f"- {e}" for e in errors] + [""]
    if warnings:
        lines += ["## V1 提示", ""] + [f"- {w}" for w in warnings] + [""]
    bad = [e for e in v2 if e["status"] in ("mismatch", "source_problem", "verified_double_rounding")]
    if bad:
        lines += ["## V2 不一致与取数问题", "", "| 结果行 | 状态 | 明细 |", "|---|---|---|"]
        for entry in bad:
            detail = "; ".join(f"{k}: 报告{f['reported']} vs 源{fmt(f['source'], 4)}"
                               + ("（两次取整）" if f["ok"] == "rounding" else "")
                               for k, f in entry["fields"].items() if f["ok"] is not True)
            detail = "; ".join(filter(None, [detail] + entry["problems"]))
            if rows_by_id[entry["id"]].get("known_issue"):
                detail += f"；已登记 {rows_by_id[entry['id']]['known_issue']}（保留原报告）"
            lines.append(f"| {entry['id']} | {entry['status']} | {detail} |")
        lines.append("")
    if counts:
        lines += ["## 头条计数复核", "", "| ID | 结论 | 报告 | 重算 | 一致 |", "|---|---|---|---|---|"]
        for c in counts:
            lines.append(f"| {c['id']} | {c['claim']} | {c['reported']} | {c['computed']} | {'是' if c['ok'] else '**否**'} |")
        lines.append("")
    lines += ["## V3 文档问题跟踪", "", "| ID | 状态 | 文件 | 说明 |", "|---|---|---|---|"]
    for item in v3:
        lines.append(f"| {item['id']} | {item['state']} | `{item['file']}` | {item['title']} |")
    lines += ["", "## V5 范围规则影响", ""]
    for rule, hits in scope_hits.items():
        unique = {h["row"]: h["outcome"] for h in hits}
        lines.append(f"- {rule}：{len(unique)} 个结果行（被 {len({h['claim'] for h in hits})} 条结论引用），结局分布 " +
                     ", ".join(f"{k}×{v}" for k, v in sorted(_count(unique.values()).items())))
    lines.append("")
    (VIEWS / "validation.md").write_text("\n".join(lines), encoding="utf-8")


def _count(items):
    out = defaultdict(int)
    for item in items:
        out[item] += 1
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strict", action="store_true", help="exit non-zero on V2 mismatches too")
    args = parser.parse_args()

    hw = load_yaml("hardware.yaml")
    datasets = load_yaml("datasets.yaml")["datasets"]
    evidence = load_yaml("evidence.yaml")["evidence"]
    results = load_yaml("results.yaml")
    claims = load_yaml("claims.yaml")
    coverage = json.loads((REPO / "docs/calibration/coverage_matrix.json").read_text(encoding="utf-8"))

    v1 = check_structure(hw, datasets, evidence, results, claims, coverage)
    v2 = check_numbers(results, evidence)
    v2_by_id = {e["id"]: e for e in v2}
    v3 = check_known_issues(claims)

    # tmp/ is not versioned: on a fresh clone the experiment outputs are absent. Structure, evidence
    # hashes and doc issues still run; number checks, derived checks and views need the sources, so
    # they are skipped and the committed views are left as they are.
    missing = sorted({p.split("source missing: ", 1)[1] for e in v2 for p in e["problems"] if "source missing: " in p})
    if missing:
        print(f"V1 errors={len(v1[0])} warnings={len(v1[1])} tmp_links={v1[2]['markdown_links_into_unversioned_tmp']} evidence_files={v1[2]['evidence_files']}")
        for error in v1[0]:
            print(" ", error)
        print(f"V2 skipped: {len(missing)} source files are absent (tmp/ is not versioned), e.g. {missing[0]}")
        print("V3 " + " ".join(f"{i['id']}={i['state']}" for i in v3))
        print("counts, derived checks and views skipped; committed views left unchanged")
        return 1 if (v1[0] or args.strict) else 0

    coverage_view, scope_hits = hardware_coverage(claims, results, datasets, v2_by_id)
    nominal = nominal_check(hw, datasets, results, v2_by_id)
    counts = check_counts(claims, results, v2_by_id)
    fingerprint = lens_fingerprint(hw, datasets, results, v2_by_id)
    write_views(hw, datasets, evidence, results, claims, v1, v2, v3, coverage_view, scope_hits, nominal,
                counts, fingerprint)

    summary = {"v1": {"errors": v1[0], "warnings": v1[1], "metrics": v1[2]},
               "v2": v2, "v3": v3, "v4": coverage_view, "v5": scope_hits,
               "x01": {"rows": nominal[0], "scaling": nominal[1]}, "counts": counts, "x02": fingerprint}
    (VIEWS / "validation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    status_counts = _count(e["status"] for e in v2)
    print(f"V1 errors={len(v1[0])} warnings={len(v1[1])} tmp_links={v1[2]['markdown_links_into_unversioned_tmp']} evidence_files={v1[2]['evidence_files']}")
    print("V2 " + " ".join(f"{k}={v}" for k, v in sorted(status_counts.items())))
    print("V3 " + " ".join(f"{i['id']}={i['state']}" for i in v3))
    print("counts " + " ".join(f"{c['id']}={c['computed']}{'' if c['ok'] else '(reported ' + c['reported'] + ')'}" for c in counts))
    for entry in v2:
        if entry["status"] in ("mismatch", "source_problem"):
            print(" ", entry["id"], entry["status"], entry["problems"] or
                  {k: (f["reported"], f["source"]) for k, f in entry["fields"].items() if not f["ok"]})
    failed = bool(v1[0]) or (args.strict and (status_counts.get("mismatch") or not all(c["ok"] for c in counts)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
