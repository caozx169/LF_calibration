"""One read/sync/analyze pass over an existing MER3 remote capture.

Does not start, stop, reconfigure or reconnect the camera. Invoke this from a
conda environment. The calling chat schedules subsequent checks; this tool is
bounded and returns a compact status. Only committed, complete bursts are copied.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _p in (str(_HERE), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def run_command(command, timeout):
    result = subprocess.run(command, capture_output=True, encoding="utf-8-sig", errors="replace", timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {result.stderr[-3000:]}")
    return result.stdout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="P16Gen2")
    p.add_argument("--remote-run", required=True)
    p.add_argument("--local-run", type=Path, required=True)
    p.add_argument("--sync-analyze", action="store_true")
    args = p.parse_args()
    remote = args.remote_run.replace("'", "''").rstrip("/\\")
    script = ("$ProgressPreference='SilentlyContinue'; $ErrorActionPreference='Stop'; "
              f"$state=Get-Content -LiteralPath '{remote}/capture_manifest.json' -Raw | ConvertFrom-Json; "
              "$process=Get-Process -Id $state.pid -ErrorAction SilentlyContinue; "
              "[pscustomobject]@{remote_utc=[DateTime]::UtcNow.ToString('o'); "
              "process_exists=($null -ne $process); capture=$state} | ConvertTo-Json -Depth 30 -Compress")
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    output = run_command(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", args.host,
                          "powershell", "-NoProfile", "-EncodedCommand", encoded], 45)
    snapshot = json.loads(output)
    snapshot["local_host_utc_received"] = datetime.now(timezone.utc).isoformat()
    root = args.local_run
    root.mkdir(parents=True, exist_ok=True)
    state = snapshot["capture"]
    temp = root / "capture_manifest.json.tmp"
    if state["status"] == "complete":
        # Copy the immutable producer file at completion, preserving numeric text
        # without sending the whole escaped JSON document through PowerShell.
        run_command(["scp", f"{args.host}:{args.remote_run.rstrip('/')}/capture_manifest.json", str(temp.resolve())], 45)
        state = json.loads(temp.read_text(encoding="utf-8"))
        snapshot["capture"] = state
    else:
        temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(root / "capture_manifest.json")
    temp = root / "remote_snapshot.json.tmp"
    temp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(root / "remote_snapshot.json")
    print(json.dumps({"status": state["status"], "process_exists": snapshot["process_exists"],
                      "elapsed_min": state.get("elapsed_since_stream_start_s", 0) / 60,
                      "saved_samples": state["saved_samples"], "saved_raw_frames": state["saved_raw_frames"],
                      "received_frames": state["frames_received"],
                      "incomplete_frames": state["incomplete_frames"], "receive_timeouts": state["receive_timeouts"],
                      "latest_sensor_c": state.get("latest_sample", {}).get("telemetry", {}).get("DeviceTemperature"),
                      "camera_released": state["camera_released"], "settings_restored": state["settings_restored"],
                      "error": state.get("error"), "remote_utc": snapshot["remote_utc"],
                      "local_host_utc": snapshot["local_host_utc_received"]}), flush=True)
    if args.sync_analyze:
        needed = []
        for index in range(state["saved_samples"]):
            folder = f"sample_{index:04d}"
            local = root / folder
            complete = (local / "sample.json").exists() and all(
                (local / f"frame_{repeat:02d}.raw").exists()
                and (local / f"frame_{repeat:02d}.raw").stat().st_size == 4504**2
                for repeat in range(state["frames_per_sample"]))
            if not complete:
                needed.append(f"{args.host}:{args.remote_run.rstrip('/')}/{folder}")
        if needed:
            print(json.dumps({"sync_new_samples": len(needed)}), flush=True)
            run_command(["scp", "-r", *needed, str(root.resolve()) + "/"], 900)
        from analyze_mer3_white_timeseries import analyze
        analyze(root)
    if state["status"] == "failed" or (state["status"] == "capturing" and not snapshot["process_exists"]):
        raise RuntimeError("Capture failed or its process disappeared; inspect saved state, do not restart silently")


if __name__ == "__main__":
    main()
