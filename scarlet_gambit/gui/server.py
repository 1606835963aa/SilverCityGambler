"""Zero-dependency local HTTP + SSE server for the Scarlet Gambit Apple-style GUI."""

from __future__ import annotations

import json
import mimetypes
import secrets
import threading
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from scarlet_gambit.paths import resource_path
from .controller import GuiController, relaunch_elevated

WEB_DIR = resource_path("scarlet_gambit", "gui", "web")


class LocalGuiServer:
    """Runs a localhost-only ThreadingHTTPServer with per-session CSRF token protection."""

    def __init__(
        self,
        controller: GuiController,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        on_request_exit: Callable[[], None] | None = None,
    ):
        self.controller = controller
        self.host = host
        self.token = secrets.token_hex(16)
        self._on_request_exit = on_request_exit

        handler_cls = self._make_handler()
        self._httpd = ThreadingHTTPServer((host, port), handler_cls)
        self._httpd.daemon_threads = True
        self.port: int = int(self._httpd.server_address[1])
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def start(self) -> str:
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.2}, name="sg-http", daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        try:
            self._httpd.shutdown()
            self._httpd.server_close()
        except Exception:
            pass

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        server_ref = self
        ctrl = self.controller

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return  # Keep terminal silent and clean

            def _send_bytes(self, body: bytes, content_type: str, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, obj: Any, status: int = 200) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self._send_bytes(body, "application/json; charset=utf-8", status=status)

            def _read_json_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or 0)
                if length <= 0 or length > 2 * 1024 * 1024:
                    return {}
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                    return data if isinstance(data, dict) else {}
                except json.JSONDecodeError:
                    return {}

            def _verify_token(self) -> bool:
                supplied = self.headers.get("X-SG-Token", "")
                if secrets.compare_digest(supplied, server_ref.token):
                    return True
                # Drain small unread POST payload before sending 403 to prevent Windows TCP RST (WinError 10053)
                try:
                    length = int(self.headers.get("Content-Length", "0") or 0)
                    if 0 < length <= 65536:
                        self.rfile.read(length)
                except Exception:
                    pass
                self._send_json({"ok": False, "error": "invalid_session_token"}, status=HTTPStatus.FORBIDDEN)
                return False

            def _serve_static(self, rel_path: str) -> None:
                clean = rel_path.lstrip("/") or "index.html"
                target = (WEB_DIR / clean).resolve()
                try:
                    target.relative_to(WEB_DIR.resolve())
                except ValueError:
                    self._send_bytes(b"Forbidden", "text/plain; charset=utf-8", status=403)
                    return
                if not target.is_file():
                    self._send_bytes(b"Not Found", "text/plain; charset=utf-8", status=404)
                    return
                if target.name == "index.html":
                    html = target.read_text(encoding="utf-8").replace("__SG_SESSION_TOKEN__", server_ref.token)
                    self._send_bytes(html.encode("utf-8"), "text/html; charset=utf-8")
                    return
                ctype, _ = mimetypes.guess_type(str(target))
                if target.suffix == ".js":
                    ctype = "application/javascript; charset=utf-8"
                elif target.suffix == ".css":
                    ctype = "text/css; charset=utf-8"
                elif target.suffix == ".webp":
                    ctype = "image/webp"
                elif not ctype:
                    ctype = "application/octet-stream"
                self._send_bytes(target.read_bytes(), ctype)

            def _serve_sse(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()

                last_rev = -1
                try:
                    while not ctrl._shutdown_event.is_set():
                        cur_rev = ctrl.revision
                        if cur_rev != last_rev:
                            snap = ctrl.get_state_snapshot()
                            payload = f"event: state\ndata: {json.dumps(snap, ensure_ascii=False)}\n\n".encode("utf-8")
                            self.wfile.write(payload)
                            self.wfile.flush()
                            last_rev = snap["revision"]
                        else:
                            self.wfile.write(b": heartbeat\n\n")
                            self.wfile.flush()
                        ctrl.wait_for_change(last_rev, timeout_s=10.0)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    return

            def do_GET(self) -> None:
                try:
                    self._handle_get()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                except Exception as exc:
                    self._send_json({"ok": False, "error": f"internal_error: {exc}"}, status=500)

            def _handle_get(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path

                if path == "/api/state":
                    self._send_json(ctrl.get_state_snapshot())
                    return
                if path == "/api/events":
                    self._serve_sse()
                    return
                if path == "/api/meta":
                    self._send_json(ctrl.get_meta())
                    return
                if path == "/api/app-meta":
                    self._send_json(ctrl.get_app_meta())
                    return
                if path == "/api/cards":
                    self._send_json(ctrl.get_cards())
                    return
                if path == "/api/pending":
                    self._send_json(ctrl.get_pending_cards())
                    return
                if path == "/api/feedback/list":
                    self._send_json(ctrl.get_feedback_list())
                    return
                if path.startswith("/api/feedback/image/"):
                    raw_id = urllib.parse.unquote(path[len("/api/feedback/image/") :])
                    safe_id = ctrl.anomaly_collector.validate_item_id(raw_id)
                    if not safe_id:
                        self._send_bytes(b"Bad Request", "text/plain", status=400)
                        return
                    img_bytes = ctrl.get_feedback_image(safe_id)
                    if img_bytes is None:
                        self._send_bytes(b"Not Found", "text/plain", status=404)
                        return
                    self._send_bytes(img_bytes, "image/png")
                    return
                if path == "/api/sim/status":
                    self._send_json(ctrl.get_simulation_status())
                    return
                if path.startswith("/api/card-icon/"):
                    fname = urllib.parse.unquote(path[len("/api/card-icon/") :])
                    if "/" in fname or "\\" in fname or ".." in fname or not fname.endswith(".png"):
                        self._send_bytes(b"Bad Request", "text/plain", status=400)
                        return
                    icon_file = (ctrl.icons_dir / fname).resolve()
                    try:
                        icon_file.relative_to(ctrl.icons_dir.resolve())
                    except ValueError:
                        self._send_bytes(b"Forbidden", "text/plain", status=403)
                        return
                    if not icon_file.is_file():
                        self._send_bytes(b"Not Found", "text/plain", status=404)
                        return
                    self._send_bytes(icon_file.read_bytes(), "image/png", extra_headers={"Cache-Control": "public, max-age=3600"})
                    return
                if path.startswith("/api/pending-crop/"):
                    rel = urllib.parse.unquote(path[len("/api/pending-crop/") :])
                    if ".." in rel or rel.startswith("/") or rel.startswith("\\"):
                        self._send_bytes(b"Bad Request", "text/plain", status=400)
                        return
                    crop_file = (ctrl.pending_dir / rel).resolve()
                    try:
                        crop_file.relative_to(ctrl.pending_dir.resolve())
                    except ValueError:
                        self._send_bytes(b"Forbidden", "text/plain", status=403)
                        return
                    if not crop_file.is_file():
                        self._send_bytes(b"Not Found", "text/plain", status=404)
                        return
                    self._send_bytes(crop_file.read_bytes(), "image/png")
                    return

                self._serve_static(path)

            def do_POST(self) -> None:
                try:
                    self._handle_post()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                except Exception as exc:
                    self._send_json({"ok": False, "error": f"internal_error: {exc}"}, status=500)

            def _handle_post(self) -> None:
                if not self._verify_token():
                    return
                path = urllib.parse.urlsplit(self.path).path
                body = self._read_json_body()

                if path == "/api/runner/config":
                    cfg = ctrl.update_config(body)
                    self._send_json({"ok": True, "config": cfg})
                    return
                if path == "/api/runner/start":
                    self._send_json(ctrl.start_runner(
                        coffee_level=body.get("coffee_level", ""),
                        coffee_claim=body.get("coffee_claim", False),
                        coffee_rounds=body.get("coffee_rounds", 1),
                    ))
                    return
                if path == "/api/runner/stop":
                    self._send_json(ctrl.stop_runner())
                    return
                if path == "/api/runner/toggle":
                    self._send_json(ctrl.toggle_runner())
                    return
                if path == "/api/logs/clear":
                    ctrl.clear_logs()
                    self._send_json({"ok": True})
                    return
                if path == "/api/system/refresh-env":
                    self._send_json({"ok": True, "env": ctrl.refresh_environment()})
                    return
                if path == "/api/system/relaunch-admin":
                    ok, msg = relaunch_elevated()
                    self._send_json({"ok": ok, "message": msg})
                    if ok and server_ref._on_request_exit is not None:
                        t_exit = threading.Timer(0.35, server_ref._on_request_exit)
                        t_exit.daemon = True
                        t_exit.start()
                    return
                if path == "/api/pending/ingest":
                    self._send_json(ctrl.ingest_pending_card(body))
                    return
                if path == "/api/pending/dismiss":
                    self._send_json(ctrl.dismiss_pending_card(str(body.get("queue_id") or "")))
                    return
                if path == "/api/sim/start":
                    res = ctrl.start_simulation(
                        opponent_id=str(body.get("opponent_id") or "red_rose"),
                        difficulty=str(body.get("difficulty") or "VI"),
                        games=int(body.get("games") or 12),
                        seed=int(body.get("seed") or 1000),
                        mc_samples=int(body.get("mc_samples") or 50),
                    )
                    self._send_json(res)
                    return
                if path == "/api/sim/cancel":
                    self._send_json(ctrl.cancel_simulation())
                    return
                if path == "/api/welcome/dismiss":
                    self._send_json(ctrl.dismiss_welcome())
                    return
                if path == "/api/open-url":
                    res = ctrl.open_external_url(str(body.get("url") or ""))
                    self._send_json(res, status=200 if res.get("ok") else 400)
                    return
                if path == "/api/update/check":
                    self._send_json(ctrl.check_for_update())
                    return
                if path == "/api/update/download":
                    mirror = body.get("mirror_prefix") if "mirror_prefix" in body else None
                    res = ctrl.start_update_download(mirror_prefix=mirror)
                    self._send_json(res, status=200 if res.get("ok") or res.get("error") != "invalid_mirror_prefix" else 400)
                    return
                if path == "/api/update/cancel":
                    self._send_json(ctrl.cancel_update_download())
                    return
                if path == "/api/update/install":
                    def _schedule_update_exit() -> None:
                        if server_ref._on_request_exit is not None:
                            t_exit = threading.Timer(0.35, server_ref._on_request_exit)
                            t_exit.daemon = True
                            t_exit.start()

                    exit_cb = _schedule_update_exit if server_ref._on_request_exit is not None else None
                    res = ctrl.install_downloaded_update(on_request_exit=exit_cb)
                    self._send_json(res)
                    return
                if path == "/api/update/settings":
                    res = ctrl.update_updater_settings(body)
                    self._send_json(res, status=200 if res.get("ok") else 400)
                    return
                if path == "/api/feedback/toggle":
                    self._send_json(ctrl.toggle_feedback_collect(bool(body.get("enabled"))))
                    return
                if path == "/api/feedback/delete":
                    self._send_json(ctrl.delete_feedback_item(str(body.get("item_id") or "")))
                    return
                if path == "/api/feedback/clear":
                    self._send_json(ctrl.clear_feedback_items())
                    return
                if path == "/api/feedback/open-folder":
                    self._send_json(ctrl.open_feedback_folder())
                    return
                if path == "/api/feedback/issue-url":
                    raw_ids = body.get("item_ids")
                    ids_list = [str(x) for x in raw_ids] if isinstance(raw_ids, list) else None
                    loc = str(body.get("locale")) if body.get("locale") else None
                    open_now = bool(body.get("open", False))
                    self._send_json(
                        ctrl.build_feedback_issue_url(
                            item_ids=ids_list,
                            locale=loc,
                            open_browser=open_now,
                        )
                    )
                    return

                self._send_json({"ok": False, "error": "not_found"}, status=404)

        return _Handler
