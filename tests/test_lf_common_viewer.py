"""Unit tests for lf_common.viewer."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np

from lf_common.viewer import (
    create_viewer_server,
    encode_jpg,
    make_placeholder_jpg,
    send_html,
    send_jpg,
    send_json,
    stream_mjpg,
)


def _http_get(url: str) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def _http_post(url: str, raw_body: bytes) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(
        url,
        data=raw_body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def test_viewer_server_routes_cache_control_400_503_mjpg_and_shutdown():
    state = {"mutations": 0, "seq": 1}
    cond = threading.Condition()
    stop_ev = threading.Event()
    shutdown_calls = {"count": 0}
    sample_jpg = make_placeholder_jpg(160, 120, ["Line 1", "Line 2"])
    assert sample_jpg[:2] == b"\xff\xd8"

    def on_shutdown():
        shutdown_calls["count"] += 1
        stop_ev.set()
        with cond:
            cond.notify_all()

    get_routes = {
        "/": lambda h: send_html(h, "<html><body>ok</body></html>"),
        "/api/status": lambda h: send_json(h, {"ok": True, "mutations": state["mutations"]}),
        "/snap/empty.jpg": lambda h: send_jpg(h, b""),
        "/snap/ok.jpg": lambda h: send_jpg(h, sample_jpg),
        "/qa/": lambda h: send_json(h, {"qa_path": h.path}),
        "/stream/test.mjpg": lambda h: stream_mjpg(
            h, cond, lambda: state["seq"], lambda: sample_jpg, stop_ev
        ),
    }

    def handle_action(h, payload: dict):
        state["mutations"] += 1
        send_json(h, {"ok": True, "echo": payload, "mutations": state["mutations"]})

    # First check without register_shutdown: /api/shutdown MUST NOT be registered (404)
    srv_no_sd = create_viewer_server(
        "127.0.0.1",
        0,
        get_routes,
        {"/api/action": handle_action},
        on_shutdown=on_shutdown,
        register_shutdown=False,
    )
    t_no_sd = threading.Thread(target=srv_no_sd.serve_forever, daemon=True)
    t_no_sd.start()
    port0 = srv_no_sd.server_address[1]
    try:
        code_sd, _, _ = _http_post(f"http://127.0.0.1:{port0}/api/shutdown", b"{}")
        assert code_sd == 404
    finally:
        srv_no_sd.shutdown()
        srv_no_sd.server_close()
        t_no_sd.join(timeout=2.0)

    # Now test full viewer with register_shutdown=True
    srv = create_viewer_server(
        "127.0.0.1",
        0,
        get_routes,
        {"/api/action": handle_action},
        on_shutdown=on_shutdown,
        register_shutdown=True,
        shutdown_delay_s=0.05,
    )
    t_srv = threading.Thread(target=srv.serve_forever, daemon=True)
    t_srv.start()
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    try:
        c_root, h_root, b_root = _http_get(f"{base}/")
        assert c_root == 200 and b"ok" in b_root
        assert h_root.get("Cache-Control") == "no-store"

        c_st, h_st, b_st = _http_get(f"{base}/api/status")
        assert c_st == 200
        assert h_st.get("Cache-Control") == "no-store"
        assert json.loads(b_st)["ok"] is True

        c_qa, _, b_qa = _http_get(f"{base}/qa/station_01")
        assert c_qa == 200 and json.loads(b_qa)["qa_path"] == "/qa/station_01"

        c_empty, _, _ = _http_get(f"{base}/snap/empty.jpg")
        assert c_empty == 503

        c_jpg, h_jpg, b_jpg = _http_get(f"{base}/snap/ok.jpg")
        assert c_jpg == 200 and h_jpg.get("Content-Type") == "image/jpeg" and b_jpg == sample_jpg

        # Malformed JSON -> 400 and ZERO side effects
        c_bad, _, b_bad = _http_post(f"{base}/api/action", b"{broken json")
        assert c_bad == 400
        assert json.loads(b_bad)["ok"] is False
        assert state["mutations"] == 0

        # Valid JSON -> 200 and mutation recorded
        c_ok, _, b_ok = _http_post(f"{base}/api/action", b'{"x": 42}')
        assert c_ok == 200
        assert json.loads(b_ok)["echo"] == {"x": 42}
        assert state["mutations"] == 1

        # MJPEG stream receives at least one frame then exits on shutdown
        with urllib.request.urlopen(f"{base}/stream/test.mjpg", timeout=5) as mjpg_resp:
            assert "multipart/x-mixed-replace" in mjpg_resp.headers.get("Content-Type", "")
            chunk = mjpg_resp.read(128)
            assert b"--frame\r\nContent-Type: image/jpeg" in chunk

        # One-shot /api/shutdown
        c_sd1, _, b_sd1 = _http_post(f"{base}/api/shutdown", b"{}")
        assert c_sd1 == 200 and json.loads(b_sd1)["ok"] is True
        t_srv.join(timeout=3.0)
        assert not t_srv.is_alive()
        assert shutdown_calls["count"] == 1
    finally:
        srv.server_close()


def test_encode_jpg_and_make_placeholder_jpg():
    arr = np.full((32, 48, 3), 128, dtype=np.uint8)
    jpg = encode_jpg(arr, quality=85)
    assert jpg.startswith(b"\xff\xd8")
    ph = make_placeholder_jpg(200, 100, "Waiting...")
    assert ph.startswith(b"\xff\xd8")
