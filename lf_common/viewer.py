"""Shared ThreadingHTTPServer, JSON/JPEG/MJPEG response helpers, and static resource loader."""

from __future__ import annotations

import http.server
import importlib.resources
import json
import socketserver
import threading
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np


class BadJsonError(ValueError):
    """Raised when an HTTP request body cannot be decoded as a JSON object."""


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[http.server.BaseHTTPRequestHandler],
        *,
        on_shutdown: Callable[[], None] | None = None,
    ):
        self._on_shutdown = on_shutdown
        self._shutdown_lock = threading.Lock()
        self._shutdown_started = False
        super().__init__(server_address, RequestHandlerClass)

    def request_shutdown(self, delay_s: float = 0.05) -> bool:
        """Trigger one-shot asynchronous shutdown after HTTP response has flushed."""
        with self._shutdown_lock:
            if self._shutdown_started:
                return False
            self._shutdown_started = True

        def _stop() -> None:
            if delay_s > 0.0:
                time.sleep(delay_s)
            if self._on_shutdown is not None:
                try:
                    self._on_shutdown()
                except Exception:
                    pass
            try:
                self.shutdown()
            except Exception:
                pass

        threading.Thread(target=_stop, daemon=True, name="viewer-shutdown").start()
        return True


def load_static_text(filename: str) -> str:
    """Read a text asset from ``lf_common/static/`` via ``importlib.resources``."""
    return importlib.resources.files("lf_common").joinpath("static", filename).read_text(encoding="utf-8")


def parse_query_params(handler: http.server.BaseHTTPRequestHandler) -> dict[str, list[str]]:
    """Parse query string parameters from an HTTP request handler's ``path``."""
    return parse_qs(urlparse(handler.path).query, keep_blank_values=True)


def send_bytes(
    handler: http.server.BaseHTTPRequestHandler,
    code: int,
    content_type: str,
    data: bytes,
    *,
    cache_control: str = "no-store",
) -> None:
    payload = bytes(data)
    handler.send_response(int(code))
    handler.send_header("Content-Type", content_type)
    if cache_control:
        handler.send_header("Cache-Control", cache_control)
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    handler.wfile.write(payload)


def send_json(
    handler: http.server.BaseHTTPRequestHandler,
    obj: Any,
    code: int = 200,
) -> None:
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    send_bytes(handler, code, "application/json; charset=utf-8", data, cache_control="no-store")


def send_html(
    handler: http.server.BaseHTTPRequestHandler,
    html: str | bytes,
    code: int = 200,
) -> None:
    data = html.encode("utf-8") if isinstance(html, str) else bytes(html)
    send_bytes(handler, code, "text/html; charset=utf-8", data, cache_control="no-store")


def send_jpg(handler: http.server.BaseHTTPRequestHandler, jpg: bytes | None) -> None:
    if not jpg:
        handler.send_error(503)
        return
    send_bytes(handler, 200, "image/jpeg", jpg, cache_control="no-store")


def read_json(handler: http.server.BaseHTTPRequestHandler, *, max_bytes: int = 10 * 1024 * 1024) -> dict[str, Any]:
    """Read and parse a JSON object request body, raising :class:`BadJsonError` if invalid."""
    raw_len = handler.headers.get("Content-Length", "0")
    try:
        n = int(raw_len or "0")
    except ValueError as exc:
        raise BadJsonError(f"Invalid Content-Length: {raw_len!r}") from exc
    if n < 0 or n > max_bytes:
        raise BadJsonError(f"Content-Length out of range: {n}")
    if n == 0:
        return {}
    raw = handler.rfile.read(n)
    try:
        text = raw.decode("utf-8")
        obj = json.loads(text)
    except Exception as exc:
        raise BadJsonError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise BadJsonError("JSON request body must be an object")
    return obj


def stream_mjpg(
    handler: http.server.BaseHTTPRequestHandler,
    cond: threading.Condition,
    seq_fn: Callable[[], int],
    jpg_fn: Callable[[], bytes | None],
    stop_event: threading.Event,
) -> None:
    """Stream multipart/x-mixed-replace JPEG frames until stopped or client disconnects."""
    handler.send_response(200)
    handler.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
    handler.send_header("Pragma", "no-cache")
    handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
    handler.end_headers()
    last_seq = -1
    try:
        while not stop_event.is_set():
            with cond:
                cond.wait_for(lambda: seq_fn() != last_seq or stop_event.is_set(), timeout=1.0)
                if stop_event.is_set():
                    break
                cur_seq = seq_fn()
                jpg = jpg_fn()
                if cur_seq == last_seq or not jpg:
                    continue
                last_seq = cur_seq
            hdr = (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
            )
            handler.wfile.write(hdr)
            handler.wfile.write(jpg)
            handler.wfile.write(b"\r\n")
            handler.wfile.flush()
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
        pass


def encode_jpg(img: np.ndarray, quality: int = 80) -> bytes:
    """Encode an image array to JPEG bytes."""
    ok, jpg = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return jpg.tobytes()


def make_placeholder_jpg(w: int, h: int, text_or_lines: str | Sequence[str]) -> bytes:
    """Render a dark-slate placeholder JPEG containing one or more status lines."""
    lines = [text_or_lines] if isinstance(text_or_lines, str) else list(text_or_lines)
    if not lines:
        lines = [""]
    img = np.zeros((int(h), int(w), 3), dtype=np.uint8)
    img[:] = (20, 24, 31)
    y0 = max(36, int(h) // 2 - 18 * (len(lines) - 1))
    for i, text in enumerate(lines):
        cv2.putText(
            img,
            str(text),
            (24, y0 + i * 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72 if i == 0 else 0.56,
            (185, 205, 225) if i == 0 else (130, 150, 175),
            2 if i == 0 else 1,
            cv2.LINE_AA,
        )
    return encode_jpg(img, quality=82)


def create_viewer_server(
    host: str,
    port: int,
    get_routes: Mapping[str, Callable[[http.server.BaseHTTPRequestHandler], None]],
    post_routes: Mapping[str, Callable[[http.server.BaseHTTPRequestHandler, dict[str, Any]], None]],
    on_shutdown: Callable[[], None] | None = None,
    *,
    register_shutdown: bool = False,
    shutdown_delay_s: float = 0.05,
) -> ThreadingHTTPServer:
    """Create a configured :class:`ThreadingHTTPServer` with strict JSON validation.

    GET routes match exact paths first, then longest prefix keys ending in ``/``
    (excluding ``/`` itself). POST routes parse JSON strictly via :func:`read_json`
    before invoking the route handler, returning HTTP 400 with zero side effects
    on malformed JSON. ``/api/shutdown`` is registered only when explicitly
    provided in ``post_routes`` or when ``register_shutdown=True``.
    """
    exact_get: dict[str, Callable[[http.server.BaseHTTPRequestHandler], None]] = {}
    prefix_get: list[tuple[str, Callable[[http.server.BaseHTTPRequestHandler], None]]] = []
    for route, fn in get_routes.items():
        if route != "/" and route.endswith("/"):
            prefix_get.append((route, fn))
        else:
            exact_get[route] = fn
    prefix_get.sort(key=lambda kv: len(kv[0]), reverse=True)

    post_map = dict(post_routes)
    if register_shutdown and "/api/shutdown" not in post_map:
        def _handle_shutdown(handler: http.server.BaseHTTPRequestHandler, _payload: dict[str, Any]) -> None:
            send_json(handler, {"ok": True})
            srv = handler.server
            if isinstance(srv, ThreadingHTTPServer):
                srv.request_shutdown(delay_s=shutdown_delay_s)

        post_map["/api/shutdown"] = _handle_shutdown

    class _ViewerHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            fn = exact_get.get(path)
            if fn is None:
                for pfx, pfn in prefix_get:
                    if path.startswith(pfx):
                        fn = pfn
                        break
            if fn is None:
                send_json(self, {"ok": False, "error": "Not found"}, code=404)
                return
            fn(self)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            fn = post_map.get(path)
            if fn is None:
                try:
                    raw_len = int(self.headers.get("Content-Length", "0") or "0")
                    if 0 < raw_len <= 1024 * 1024:
                        self.rfile.read(raw_len)
                except Exception:
                    pass
                send_json(self, {"ok": False, "error": "Not found"}, code=404)
                return
            try:
                payload = read_json(self)
            except BadJsonError as exc:
                send_json(self, {"ok": False, "error": str(exc)}, code=400)
                return
            fn(self, payload)

    return ThreadingHTTPServer((host, int(port)), _ViewerHandler, on_shutdown=on_shutdown)
