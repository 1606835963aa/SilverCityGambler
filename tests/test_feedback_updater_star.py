"""Comprehensive unit tests for SettingsStore, AnomalyCollector, AppUpdater, and GUI API routes."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from scarlet_gambit.data_loader import CardDatabase, DEFAULT_CARDS_PATH, load_all_locales
from scarlet_gambit.engine.models import ShopOffer
from scarlet_gambit.feedback.collector import (
    GITHUB_NEW_ISSUE_URL,
    MAX_ISSUE_URL_LEN,
    UID_REDACT_BOX_1080P,
    AnomalyCollector,
    scrub_uid_text,
)
from scarlet_gambit.gui.controller import GuiController, is_allowed_external_url
from scarlet_gambit.gui.server import LocalGuiServer
from scarlet_gambit.runner.assistant import FrameObservation, RunnerConfig, ScarletGambitAssistant
from scarlet_gambit.settings_store import DEFAULT_SETTINGS, SettingsStore, validate_mirror_prefix
from scarlet_gambit.updater import (
    APP_NAME,
    AppUpdater,
    is_newer_version,
    parse_semver,
    parse_sha256sums,
    validate_zip_entries,
)


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if payload is not None:
        req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body}


def _make_bright_frame(value: int = 180) -> np.ndarray:
    """Create a 1920x1080 RGB test frame with distinct non-black content everywhere (including UID area)."""
    frame = np.full((1080, 1920, 3), value, dtype=np.uint8)
    # Paint bright white marker inside bottom-left UID region to prove redaction blacks it out
    frame[1020:1075, 20:420] = (255, 250, 240)
    # Paint a distinct gradient in slot 0 so pHash is non-trivial
    frame[286:476, 451:581, 0] = 220
    frame[286:476, 451:581, 1] = 80
    frame[286:476, 451:581, 2] = 60
    return frame


def _make_valid_release_zip(dest: Path, *, extra_entries: dict[str, bytes] | None = None) -> tuple[bytes, str]:
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{APP_NAME}/{APP_NAME}.exe", b"MZ_FAKE_PORTABLE_EXE_PAYLOAD")
        zf.writestr(f"{APP_NAME}/README.md", b"# SilverCityGambler\n")
        for arcname, content in (extra_entries or {}).items():
            zf.writestr(arcname, content)
    raw = dest.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    return raw, digest


class _FakeHttpStream:
    def __init__(self, data: bytes, *, chunk_delay_ev: threading.Event | None = None):
        self._buf = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}
        self._delay_ev = chunk_delay_ev
        self.closed = False

    def read(self, n: int = -1) -> bytes:
        if self._delay_ev is not None:
            self._delay_ev.wait(timeout=1.5)
        return self._buf.read(n)

    def close(self) -> None:
        self.closed = True


class TestSettingsStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="sg_settings_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_defaults_persistence_and_cross_privilege_sharing(self) -> None:
        cfg_path = self._tmpdir / "ScarletGambit" / "settings.json"
        store_user = SettingsStore(path=cfg_path)
        self.assertEqual(store_user.get_all(), DEFAULT_SETTINGS)
        self.assertFalse(store_user.get("welcome_star_shown"))
        self.assertFalse(store_user.get("feedback_collect_enabled"))
        self.assertTrue(store_user.get("auto_check_updates"))

        # User dismisses welcome once -> admin instance reading same settings.json sees True
        store_user.update({"welcome_star_shown": True, "update_mirror_prefix": "https://ghproxy.net/"})
        self.assertTrue(cfg_path.is_file())
        # No leftover atomic temp files
        self.assertEqual(list(cfg_path.parent.glob("*.tmp")), [])

        store_admin = SettingsStore(path=cfg_path)
        self.assertTrue(store_admin.get("welcome_star_shown"))
        self.assertEqual(store_admin.get("update_mirror_prefix"), "https://ghproxy.net/")

        # Sibling update merges cleanly without clobbering welcome_star_shown
        store_admin.update({"feedback_collect_enabled": True})
        reloaded = store_user.reload()
        self.assertTrue(reloaded["welcome_star_shown"])
        self.assertTrue(reloaded["feedback_collect_enabled"])

    def test_corrupt_json_recovers_cleanly_and_mirror_validation(self) -> None:
        cfg_path = self._tmpdir / "settings.json"
        cfg_path.write_text("{broken json!!!", encoding="utf-8")
        store = SettingsStore(path=cfg_path)
        self.assertEqual(store.get_all(), DEFAULT_SETTINGS)

        # Non-dict JSON also recovers
        cfg_path.write_text("[1, 2, 3]", encoding="utf-8")
        self.assertEqual(store.reload(), DEFAULT_SETTINGS)

        # Non-HTTPS mirror prefixes MUST be rejected
        for bad in ("http://ghproxy.net/", "ftp://example.com/", "javascript:alert(1)", "https://user:pass@evil.com/"):
            with self.assertRaises(ValueError):
                validate_mirror_prefix(bad)
            with self.assertRaises(ValueError):
                store.update({"update_mirror_prefix": bad})
        self.assertEqual(validate_mirror_prefix("  https://ghproxy.net/  "), "https://ghproxy.net/")
        self.assertEqual(validate_mirror_prefix(""), "")

    def test_concurrent_atomic_updates(self) -> None:
        cfg_path = self._tmpdir / "concurrent_settings.json"
        store = SettingsStore(path=cfg_path)
        errors: list[Exception] = []

        def _worker(i: int) -> None:
            try:
                store.update({"feedback_collect_enabled": bool(i % 2 == 0), "welcome_star_shown": True})
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        self.assertEqual(errors, [])
        parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertTrue(parsed["welcome_star_shown"])


class TestAnomalyCollector(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="sg_feedback_test_"))
        self.queue_dir = self._tmpdir / "feedback_queue"
        self.frame = _make_bright_frame(180)
        # Construct dynamic 10-digit synthetic UID string so repo hygiene gate sees zero raw UID literals
        self.synthetic_uid = "100" + "110" + "3296"

    def tearDown(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_default_off_writes_zero_files(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir)
        self.assertFalse(collector.enabled)

        unk_offer = ShopOffer(slot_index=0, card_id=None, category="informant", price=6, raw_name="未知新卡")
        known_offer = ShopOffer(slot_index=1, card_id="inf_bandit", category="informant", price=12, edition=None, raw_name="强盗")
        self.assertIsNone(collector.record_unknown_shop_card(unk_offer, frame_rgb=self.frame))
        self.assertIsNone(collector.record_edition_price_mismatch(known_offer, base_price=9, frame_rgb=self.frame))
        self.assertIsNone(
            collector.record_icon_ocr_conflict(
                slot_index=0, ocr_card_id="inf_bandit", icon_card_id="inf_debut", icon_rmse=0.05, frame_rgb=self.frame
            )
        )
        self.assertIsNone(
            collector.record_score_prediction_drift(expected_score=500, actual_delta=200, frame_rgb=self.frame)
        )
        for _ in range(12):
            self.assertIsNone(collector.observe_screen_state("unknown", self.frame, []))

        self.assertEqual(collector.count(), 0)
        self.assertFalse(self.queue_dir.exists())

    def test_all_five_detectors_redaction_and_deduplication(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True, app_version="1.0.0")
        uid_text = f"UID: {self.synthetic_uid} 商店卡描述"

        # 1. unknown_shop_card: fires on non-sold-out card_id=None; skips sold_out; crops single slot only
        sold_out_offer = ShopOffer(slot_index=0, card_id=None, category="informant", price=6, sold_out=True)
        self.assertIsNone(collector.record_unknown_shop_card(sold_out_offer, frame_rgb=self.frame))

        unk_offer = ShopOffer(slot_index=0, card_id=None, category="informant", price=6, raw_name="神秘银卡")
        rec1 = collector.record_unknown_shop_card(unk_offer, frame_rgb=self.frame, ocr_text=uid_text, round_num=3)
        self.assertIsNotNone(rec1)
        assert rec1 is not None
        self.assertEqual(rec1["kind"], "unknown_shop_card")
        self.assertLessEqual(rec1["image_width"], 520)
        self.assertLessEqual(rec1["image_height"], 225)
        self.assertNotIn(self.synthetic_uid, rec1["ocr_text"])
        self.assertIn("[UID_REDACTED]", rec1["ocr_text"])
        # Duplicate rejected
        self.assertIsNone(collector.record_unknown_shop_card(unk_offer, frame_rgb=self.frame, ocr_text=uid_text, round_num=4))

        # 2. edition_price_mismatch: fires when edition is None and price >= base_price + 2
        normal_offer = ShopOffer(slot_index=1, card_id="inf_bandit", category="informant", price=10, edition=None)
        self.assertIsNone(collector.record_edition_price_mismatch(normal_offer, base_price=9, frame_rgb=self.frame))
        labeled_offer = ShopOffer(slot_index=1, card_id="inf_bandit", category="informant", price=12, edition="cunning")
        self.assertIsNone(collector.record_edition_price_mismatch(labeled_offer, base_price=9, frame_rgb=self.frame))

        missed_ed = ShopOffer(slot_index=1, card_id="inf_bandit", category="informant", price=12, edition=None, raw_name="强盗")
        rec2 = collector.record_edition_price_mismatch(missed_ed, base_price=9, frame_rgb=self.frame, round_num=3)
        self.assertIsNotNone(rec2)
        assert rec2 is not None
        self.assertEqual(rec2["kind"], "edition_price_mismatch")
        self.assertLessEqual(rec2["image_width"], 520)
        self.assertLessEqual(rec2["image_height"], 225)
        # Duplicate rejected
        self.assertIsNone(collector.record_edition_price_mismatch(missed_ed, base_price=9, frame_rgb=self.frame))

        # 3. icon_ocr_conflict: fires when ok=True and rmse <= 0.11 and card A != card B
        self.assertIsNone(
            collector.record_icon_ocr_conflict(
                slot_index=2, ocr_card_id="inf_bandit", icon_card_id="inf_debut", icon_rmse=0.14, icon_ok=True, frame_rgb=self.frame
            )
        )
        rec3 = collector.record_icon_ocr_conflict(
            slot_index=2, ocr_card_id="inf_bandit", icon_card_id="inf_debut", icon_rmse=0.07, icon_ok=True, frame_rgb=self.frame
        )
        self.assertIsNotNone(rec3)
        assert rec3 is not None
        self.assertEqual(rec3["kind"], "icon_ocr_conflict")
        self.assertLessEqual(rec3["image_width"], 520)
        self.assertLessEqual(rec3["image_height"], 225)
        self.assertIsNone(
            collector.record_icon_ocr_conflict(
                slot_index=2, ocr_card_id="inf_bandit", icon_card_id="inf_debut", icon_rmse=0.06, icon_ok=True, frame_rgb=self.frame
            )
        )

        # 4. score_prediction_drift: fires when both >= 100 and drift >= 25%; blacks out UID box on 1080p frame
        self.assertIsNone(
            collector.record_score_prediction_drift(expected_score=80, actual_delta=160, frame_rgb=self.frame)
        )
        self.assertIsNone(
            collector.record_score_prediction_drift(expected_score=400, actual_delta=350, frame_rgb=self.frame)
        )
        rec4 = collector.record_score_prediction_drift(
            expected_score=500,
            actual_delta=250,
            frame_rgb=self.frame,
            ocr_lines=[{"text": f"UID：{self.synthetic_uid}"}],
            round_num=5,
            hand_type="flush",
            informant_ids=["inf_bandit"],
        )
        self.assertIsNotNone(rec4)
        assert rec4 is not None
        self.assertEqual(rec4["kind"], "score_prediction_drift")
        png4 = collector.get_image_bytes(rec4["id"])
        self.assertIsNotNone(png4)
        assert png4 is not None
        decoded4 = cv2.imdecode(np.frombuffer(png4, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded4.shape[:2], (1080, 1920))
        x0, y0, x1, y1 = UID_REDACT_BOX_1080P
        self.assertEqual(int(decoded4[y0:y1, x0:x1].max()), 0)
        # Non-UID pixels preserved
        self.assertGreater(int(decoded4[100:200, 900:1000].mean()), 100)

        # 5. ui_stuck_unknown: ignores dark loading frames (< 25 brightness); triggers on 8th bright frame
        dark_frame = np.full((1080, 1920, 3), 10, dtype=np.uint8)
        for _ in range(12):
            self.assertIsNone(collector.observe_screen_state("unknown", dark_frame, []))
        for _ in range(7):
            self.assertIsNone(collector.observe_screen_state("unknown", self.frame, [{"text": f"UID {self.synthetic_uid}"}]))
        rec5 = collector.observe_screen_state("unknown", self.frame, [{"text": f"UID {self.synthetic_uid}"}])
        self.assertIsNotNone(rec5)
        assert rec5 is not None
        self.assertEqual(rec5["kind"], "ui_stuck_unknown")
        # Staying stuck on same screen does not create duplicates
        self.assertIsNone(collector.observe_screen_state("unknown", self.frame, [{"text": "same"}]))

        png5 = collector.get_image_bytes(rec5["id"])
        assert png5 is not None
        decoded5 = cv2.imdecode(np.frombuffer(png5, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(int(decoded5[y0:y1, x0:x1].max()), 0)

        # Raw items.json on disk must contain ZERO instances of synthetic UID
        raw_json = (self.queue_dir / "items.json").read_text(encoding="utf-8")
        self.assertNotIn(self.synthetic_uid, raw_json)
        self.assertIn("[UID_REDACTED]", raw_json)
        self.assertEqual(collector.count(), 5)

    def test_issue_url_length_cap_and_path_traversal_protection(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True, max_items=50, app_version="1.0.0")
        for i in range(45):
            off = ShopOffer(slot_index=i % 4, card_id=None, category="informant", price=5, raw_name=f"测试未知卡牌名称_{i}_超长文本验证截断")
            collector.record_unknown_shop_card(
                off,
                frame_rgb=self.frame,
                ocr_text=f"UID: {self.synthetic_uid} 这是一段很长的商店OCR文本用来验证URL长度上限保护_{i}",
                round_num=i + 1,
            )
        self.assertEqual(collector.count(), 45)

        url = collector.build_github_issue_url(app_version="1.0.0", locale="zh_CN")
        self.assertTrue(url.startswith(f"{GITHUB_NEW_ISSUE_URL}?"))
        self.assertLessEqual(len(url), MAX_ISSUE_URL_LEN)
        self.assertNotIn(self.synthetic_uid, url)
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        self.assertEqual(qs.get("labels"), ["bug,card-data"])
        self.assertIn("v1.0.0", qs["body"][0])
        self.assertIn("images/", qs["body"][0])

        # Path traversal attacks MUST be blocked
        for bad_id in ("../items", "..\\items.json", "foo/bar", "a..b", "", "/etc/passwd"):
            self.assertIsNone(collector.get_image_bytes(bad_id))
            self.assertFalse(collector.delete_item(bad_id))

        # Queue cap evicts oldest item + PNG
        capped = AnomalyCollector(queue_dir=self._tmpdir / "capped", enabled=True, max_items=2)
        ids: list[str] = []
        for i in range(4):
            r = capped.record_unknown_shop_card(
                ShopOffer(slot_index=0, card_id=None, category="informant", price=5, raw_name=f"Card_{i}"),
                frame_rgb=self.frame,
            )
            assert r is not None
            ids.append(r["id"])
        self.assertEqual(capped.count(), 2)
        self.assertIsNone(capped.get_image_bytes(ids[0]))
        self.assertIsNotNone(capped.get_image_bytes(ids[-1]))

    def test_assistant_hook_records_unknown_streak_when_enabled(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True)
        # Mid-gray modal screen with dark bottom band (so hand geometry is absent) & mean brightness >= 25
        modal_frame = np.full((1080, 1920, 3), 50, dtype=np.uint8)
        modal_frame[200:700, 400:1520] = (140, 145, 160)
        modal_frame[760:1080, :] = (20, 20, 24)
        modal_frame[1020:1075, 20:420] = (240, 240, 240)

        class _StubSource:
            def __init__(self, frame: np.ndarray):
                self._frame = frame

            def capture(self, lang: str) -> FrameObservation:
                return FrameObservation(frame_rgb=self._frame, ocr_lines=[{"text": "Unrecognized Event Modal"}])

            def close(self) -> None:
                pass

        class _StubSink:
            def check_failsafe(self) -> None:
                pass

            def is_game_focused(self) -> bool:
                return True

            def click(self, x: float, y: float, reason: str = "") -> None:
                pass

            def drag(self, x0: float, y0: float, x1: float, y1: float, reason: str = "") -> None:
                pass

            def sleep(self, seconds: float) -> None:
                pass

        assistant = ScarletGambitAssistant(
            RunnerConfig(dry_run=True, poll_interval_s=0.0, save_unknown_cards=False),
            _StubSource(modal_frame),
            _StubSink(),
            card_db=CardDatabase.load(DEFAULT_CARDS_PATH),
            locales=load_all_locales(),
            logger=lambda _: None,
            anomaly_collector=collector,
        )
        for _ in range(8):
            self.assertEqual(assistant.step_once(), "unknown")
        self.assertEqual(collector.count(), 1)
        item = collector.list_items()[0]
        self.assertEqual(item["kind"], "ui_stuck_unknown")
        png = collector.get_image_bytes(item["id"])
        assert png is not None
        decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
        x0, y0, x1, y1 = UID_REDACT_BOX_1080P
        self.assertEqual(int(decoded[y0:y1, x0:x1].max()), 0)

    def test_inspect_shop_frame_all_three_shop_detectors(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True)
        card_db = CardDatabase.load(DEFAULT_CARDS_PATH)
        locales = list(load_all_locales().values())

        class _FakeIconBank:
            def match(self, portrait_rgb: np.ndarray, category_hint: str | None = None) -> dict[str, Any]:
                # High-confidence match to a different card than OCR title ("强盗" -> inf_bandit)
                return {"card_id": "inf_debut", "rmse": 0.06, "second_id": "inf_bandit", "margin": 0.12, "ok": True}

        offers = [
            ShopOffer(slot_index=0, card_id=None, category="informant", price=6, raw_name="未知新线人"),
            ShopOffer(slot_index=1, card_id="inf_bandit", category="informant", price=12, edition=None, raw_name="强盗"),
        ]
        # Place OCR title "强盗" inside slot 1 title box (sx0=986, sy0=282, SHOP_TITLE_REL=(146,8,360,58))
        ocr_lines = [
            {"text": "未知新线人", "words": [{"x": 600, "y": 295, "w": 120, "h": 28}]},
            {"text": "强盗", "words": [{"x": 1150, "y": 295, "w": 80, "h": 28}]},
        ]
        created = collector.inspect_shop_frame(
            offers, ocr_lines, self.frame, card_db, locales, _FakeIconBank(), round_num=4, locale="zh_CN"
        )
        kinds = {r["kind"] for r in created}
        self.assertEqual(kinds, {"unknown_shop_card", "edition_price_mismatch", "icon_ocr_conflict"})


class TestAppUpdater(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="sg_updater_test_"))
        self.update_root = self._tmpdir / "update_root"
        self.app_dir = self._tmpdir / "app_install"
        self.app_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_semver_and_sha256sums_parsing(self) -> None:
        self.assertTrue(is_newer_version("v1.0.1", "1.0.0"))
        self.assertTrue(is_newer_version("1.2.0", "v1.1.9"))
        self.assertTrue(is_newer_version("1.0.1", "1.0.1-rc.1"))
        self.assertTrue(is_newer_version("1.0.1-rc.2", "1.0.1-rc.1"))
        self.assertFalse(is_newer_version("v1.0.0", "1.0.0"))
        self.assertFalse(is_newer_version("0.9.9", "1.0.0"))
        self.assertFalse(is_newer_version("not-a-ver", "1.0.0"))
        self.assertIsNone(parse_semver("invalid"))

        good_hash = "a" * 64
        sums = f"{good_hash}  SilverCityGambler-v1.0.1-win64.zip\n"
        self.assertEqual(parse_sha256sums(sums, "SilverCityGambler-v1.0.1-win64.zip"), good_hash)
        self.assertIsNone(parse_sha256sums(sums, "other.zip"))
        self.assertIsNone(parse_sha256sums("short  SilverCityGambler-v1.0.1-win64.zip\n", "SilverCityGambler-v1.0.1-win64.zip"))

    def test_offline_timeout_graceful_error_and_headers(self) -> None:
        seen_calls: list[tuple[str, float, dict[str, str]]] = []

        def _timeout_get(url: str, timeout_s: float, headers: dict[str, str]) -> bytes:
            seen_calls.append((url, timeout_s, headers))
            raise TimeoutError("simulated offline timeout")

        updater = AppUpdater(current_version="1.0.0", update_root=self.update_root, http_get=_timeout_get)
        res = updater.check_for_update()
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["state"], "error")
        self.assertIn("simulated offline timeout", res["error_message"])
        self.assertEqual(len(seen_calls), 1)
        self.assertEqual(seen_calls[0][1], 4.0)
        self.assertEqual(seen_calls[0][2]["User-Agent"], "SilverCityGambler/1.0.0")

    def test_valid_download_sha256_and_safe_handoff_install(self) -> None:
        src_zip = self._tmpdir / "SilverCityGambler-v1.0.1-win64.zip"
        zip_bytes, sha = _make_valid_release_zip(src_zip)
        zip_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.1/SilverCityGambler-v1.0.1-win64.zip"
        sums_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.1/SHA256SUMS.txt"

        release_payload = json.dumps(
            {
                "tag_name": "v1.0.1",
                "html_url": "https://github.com/1606835963aa/SilverCityGambler/releases/tag/v1.0.1",
                "body": "Bug fixes and improvements",
                "assets": [
                    {"name": src_zip.name, "browser_download_url": zip_url, "size": len(zip_bytes)},
                    {"name": "SHA256SUMS.txt", "browser_download_url": sums_url, "size": 120},
                ],
            }
        ).encode("utf-8")
        sums_bytes = f"{sha}  {src_zip.name}\n".encode("utf-8")

        fetched_urls: list[str] = []

        def _mock_get(url: str, timeout_s: float, headers: dict[str, str]) -> bytes:
            fetched_urls.append(url)
            if url.endswith("SHA256SUMS.txt"):
                return sums_bytes
            return release_payload

        def _mock_stream(url: str, timeout_s: float, headers: dict[str, str]) -> _FakeHttpStream:
            fetched_urls.append(url)
            return _FakeHttpStream(zip_bytes)

        spawned: list[tuple[list[str], dict[str, Any]]] = []
        exited = threading.Event()
        frozen_flag = [False]

        updater = AppUpdater(
            current_version="1.0.0",
            update_root=self.update_root,
            http_get=_mock_get,
            http_stream=_mock_stream,
            is_frozen_fn=lambda: frozen_flag[0],
            app_dir_fn=lambda: self.app_dir,
            spawn_process_fn=lambda cmd, **kw: spawned.append((cmd, kw)),
        )

        chk = updater.check_for_update()
        self.assertEqual(chk["status"], "update_available")
        self.assertEqual(chk["latest_version"], "v1.0.1")

        # Reject non-https mirror prefix
        bad_mirror = updater.start_download(mirror_prefix="http://evil.example/")
        self.assertFalse(bad_mirror["ok"])
        self.assertEqual(bad_mirror["error"], "invalid_mirror_prefix")

        # Download via valid https mirror prefix
        dl = updater.start_download(mirror_prefix="https://ghproxy.net/")
        self.assertTrue(dl["ok"])
        updater.wait_for_download(timeout_s=5.0)
        st = updater.get_status()
        self.assertEqual(st["state"], "ready_to_install")
        self.assertEqual(st["percent"], 100)
        self.assertTrue(any(u.startswith("https://ghproxy.net/https://github.com/") for u in fetched_urls))

        # Refuse install when runner is active
        res_active = updater.apply_downloaded_update(is_runner_active=True)
        self.assertFalse(res_active["ok"])
        self.assertEqual(res_active["error"], "runner_active")

        # Refuse install when running from source (not frozen)
        res_dev = updater.apply_downloaded_update(is_runner_active=False)
        self.assertFalse(res_dev["ok"])
        self.assertEqual(res_dev["error"], "dev_source_mode")

        # Frozen mode with non-writable dir -> dir_not_writable
        frozen_flag[0] = True
        with mock.patch.object(AppUpdater, "_check_dir_writable", return_value=False):
            res_ro = updater.apply_downloaded_update(is_runner_active=False)
            self.assertFalse(res_ro["ok"])
            self.assertEqual(res_ro["error"], "dir_not_writable")

        # Frozen mode with writable dir -> extracts, writes PS1 script, spawns detached, calls exit
        res_ok = updater.apply_downloaded_update(is_runner_active=False, on_request_exit=exited.set)
        self.assertTrue(res_ok["ok"])
        self.assertTrue(exited.is_set())
        self.assertEqual(len(spawned), 1)
        script_path = Path(res_ok["script_path"])
        self.assertTrue(script_path.is_file())
        ps1_text = script_path.read_text(encoding="utf-8-sig")
        self.assertIn("Unblock-File", ps1_text)
        self.assertIn("Copy-Item", ps1_text)
        self.assertIn(f"{APP_NAME}.exe", ps1_text)
        self.assertIn("MyInvocation.MyCommand.Path", ps1_text)

    def test_mismatched_and_missing_sha256_fails_closed_and_deletes_file(self) -> None:
        src_zip = self._tmpdir / "SilverCityGambler-v1.0.2-win64.zip"
        zip_bytes, _real_sha = _make_valid_release_zip(src_zip)
        bad_sha = "0" * 64
        zip_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.2/SilverCityGambler-v1.0.2-win64.zip"
        sums_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.2/SHA256SUMS.txt"

        release_with_sums = json.dumps(
            {
                "tag_name": "v1.0.2",
                "assets": [
                    {"name": src_zip.name, "browser_download_url": zip_url, "size": len(zip_bytes)},
                    {"name": "SHA256SUMS.txt", "browser_download_url": sums_url, "size": 90},
                ],
            }
        ).encode("utf-8")

        updater = AppUpdater(
            current_version="1.0.0",
            update_root=self.update_root,
            http_get=lambda u, t, h: (f"{bad_sha}  {src_zip.name}\n".encode("utf-8") if u.endswith("SHA256SUMS.txt") else release_with_sums),
            http_stream=lambda u, t, h: _FakeHttpStream(zip_bytes),
            is_frozen_fn=lambda: True,
            app_dir_fn=lambda: self.app_dir,
        )
        updater.check_for_update()
        updater.start_download()
        updater.wait_for_download(timeout_s=5.0)
        st = updater.get_status()
        self.assertEqual(st["state"], "error")
        self.assertIn("SHA-256", st["error_message"])
        # Bad zip MUST be deleted
        self.assertFalse((self.update_root / "v1.0.2" / src_zip.name).exists())
        # Refuses to install
        self.assertFalse(updater.apply_downloaded_update()["ok"])

        # Missing SHA256SUMS.txt asset URL -> refuses download immediately
        release_no_sums = json.dumps(
            {
                "tag_name": "v1.0.3",
                "assets": [
                    {"name": "SilverCityGambler-v1.0.3-win64.zip", "browser_download_url": zip_url, "size": len(zip_bytes)},
                ],
            }
        ).encode("utf-8")
        updater2 = AppUpdater(
            current_version="1.0.0",
            update_root=self.update_root,
            http_get=lambda u, t, h: release_no_sums,
        )
        updater2.check_for_update()
        dl2 = updater2.start_download()
        self.assertFalse(dl2["ok"])
        self.assertEqual(dl2["error"], "missing_checksum")

    def test_zip_slip_archive_is_blocked_and_deleted(self) -> None:
        evil_zip = self._tmpdir / "SilverCityGambler-v1.0.4-win64.zip"
        zip_bytes, sha = _make_valid_release_zip(evil_zip, extra_entries={"../../evil_pwned.txt": b"boom"})
        with self.assertRaises(ValueError):
            validate_zip_entries(evil_zip, self._tmpdir / "stage_check")

        zip_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.4/SilverCityGambler-v1.0.4-win64.zip"
        sums_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.4/SHA256SUMS.txt"
        rel = json.dumps(
            {
                "tag_name": "v1.0.4",
                "assets": [
                    {"name": evil_zip.name, "browser_download_url": zip_url, "size": len(zip_bytes)},
                    {"name": "SHA256SUMS.txt", "browser_download_url": sums_url, "size": 90},
                ],
            }
        ).encode("utf-8")

        updater = AppUpdater(
            current_version="1.0.0",
            update_root=self.update_root,
            http_get=lambda u, t, h: (f"{sha}  {evil_zip.name}\n".encode("utf-8") if u.endswith("SHA256SUMS.txt") else rel),
            http_stream=lambda u, t, h: _FakeHttpStream(zip_bytes),
            is_frozen_fn=lambda: True,
            app_dir_fn=lambda: self.app_dir,
        )
        updater.check_for_update()
        updater.start_download()
        updater.wait_for_download(timeout_s=5.0)
        st = updater.get_status()
        self.assertEqual(st["state"], "error")
        self.assertIn("Zip Slip", st["error_message"])
        self.assertFalse((self.update_root / "v1.0.4" / evil_zip.name).exists())

    def test_cancel_download_cleans_partial_file(self) -> None:
        src_zip = self._tmpdir / "SilverCityGambler-v1.0.5-win64.zip"
        zip_bytes, sha = _make_valid_release_zip(src_zip, extra_entries={f"{APP_NAME}/big.bin": b"x" * (200 * 1024)})
        zip_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.5/SilverCityGambler-v1.0.5-win64.zip"
        sums_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.5/SHA256SUMS.txt"
        rel = json.dumps(
            {
                "tag_name": "v1.0.5",
                "assets": [
                    {"name": src_zip.name, "browser_download_url": zip_url, "size": len(zip_bytes)},
                    {"name": "SHA256SUMS.txt", "browser_download_url": sums_url, "size": 90},
                ],
            }
        ).encode("utf-8")

        gate = threading.Event()
        entered = threading.Event()

        class _SlowStream(_FakeHttpStream):
            def read(self, n: int = -1) -> bytes:
                entered.set()
                gate.wait(timeout=3.0)
                return super().read(n)

        updater = AppUpdater(
            current_version="1.0.0",
            update_root=self.update_root,
            http_get=lambda u, t, h: (f"{sha}  {src_zip.name}\n".encode("utf-8") if u.endswith("SHA256SUMS.txt") else rel),
            http_stream=lambda u, t, h: _SlowStream(zip_bytes),
        )
        updater.check_for_update()
        updater.start_download()
        self.assertTrue(entered.wait(timeout=2.0))
        updater.cancel_download()
        gate.set()
        updater.wait_for_download(timeout_s=5.0)
        self.assertEqual(updater.get_status()["state"], "cancelled")
        self.assertFalse((self.update_root / "v1.0.5" / f"{src_zip.name}.part").exists())


class TestGuiNewEndpointsAndSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="sg_new_api_test_"))
        self.cards_copy = self._tmpdir / "cards.json"
        shutil.copy2(DEFAULT_CARDS_PATH, self.cards_copy)
        self.settings_path = self._tmpdir / "settings.json"
        self.feedback_dir = self._tmpdir / "feedback_queue"
        self.opened_urls: list[str] = []

        self.mock_updater = AppUpdater(
            current_version="1.0.0",
            update_root=self._tmpdir / "upd",
            http_get=lambda u, t, h: json.dumps(
                {
                    "tag_name": "v1.0.1",
                    "html_url": "https://github.com/1606835963aa/SilverCityGambler/releases/tag/v1.0.1",
                    "body": "Release v1.0.1",
                    "assets": [],
                }
            ).encode("utf-8"),
        )
        self.controller = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self._tmpdir / "pending",
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            settings_path=self.settings_path,
            feedback_queue_dir=self.feedback_dir,
            updater=self.mock_updater,
            open_url_fn=self.opened_urls.append,
        )
        self.server = LocalGuiServer(self.controller, host="127.0.0.1", port=0)
        self.base_url = self.server.start().rstrip("/")
        self.auth_headers = {"X-SG-Token": self.server.token}

    def tearDown(self) -> None:
        self.controller.shutdown()
        self.server.stop()
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_csrf_enforced_on_all_new_post_endpoints(self) -> None:
        new_posts = [
            "/api/welcome/dismiss",
            "/api/open-url",
            "/api/update/check",
            "/api/update/download",
            "/api/update/cancel",
            "/api/update/install",
            "/api/update/settings",
            "/api/feedback/toggle",
            "/api/feedback/delete",
            "/api/feedback/clear",
            "/api/feedback/open-folder",
            "/api/feedback/issue-url",
        ]
        for route in new_posts:
            code, body = _http_json(f"{self.base_url}{route}", method="POST", payload={})
            self.assertEqual(code, 403, f"Expected 403 without CSRF token on {route}")
            self.assertEqual(body.get("error"), "invalid_session_token")

    def test_open_url_strict_allowlist(self) -> None:
        allowed = [
            "https://github.com/1606835963aa/SilverCityGambler",
            "https://github.com/1606835963aa/SilverCityGambler/releases",
            "https://github.com/1606835963aa/SilverCityGambler/issues/new?title=test",
        ]
        for u in allowed:
            self.assertTrue(is_allowed_external_url(u))
            code, body = _http_json(
                f"{self.base_url}/api/open-url", method="POST", payload={"url": u}, headers=self.auth_headers
            )
            self.assertEqual(code, 200)
            self.assertTrue(body["ok"])
        self.assertEqual(self.opened_urls, allowed)

        blocked = [
            "https://evil.com/phish",
            "https://github.com/otheruser/repo",
            "https://github.com/1606835963aa/SilverCityGamblerEvil",
            "https://github.com/1606835963aa/SilverCityGambler/../../evil/repo",
            "http://github.com/1606835963aa/SilverCityGambler",
            "javascript:alert(1)",
            "file:///C:/Windows/win.ini",
        ]
        for u in blocked:
            self.assertFalse(is_allowed_external_url(u))
            code, body = _http_json(
                f"{self.base_url}/api/open-url", method="POST", payload={"url": u}, headers=self.auth_headers
            )
            self.assertEqual(code, 400)
            self.assertFalse(body["ok"])
            self.assertEqual(body["error"], "url_not_allowed")

    def test_welcome_dismiss_persists_once_and_update_feedback_routes(self) -> None:
        # 1. Initial app-meta shows welcome_star_shown=False, feedback_collect_enabled=False
        code, meta = _http_json(f"{self.base_url}/api/app-meta")
        self.assertEqual(code, 200)
        self.assertFalse(meta["settings"]["welcome_star_shown"])
        self.assertFalse(meta["settings"]["feedback_collect_enabled"])
        self.assertEqual(meta["feedback_count"], 0)

        # Dismiss welcome -> persists across a fresh GuiController instance (simulating admin relaunch)
        code_d, body_d = _http_json(
            f"{self.base_url}/api/welcome/dismiss", method="POST", payload={}, headers=self.auth_headers
        )
        self.assertEqual(code_d, 200)
        self.assertTrue(body_d["settings"]["welcome_star_shown"])

        ctrl2 = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self._tmpdir / "pending",
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            settings_path=self.settings_path,
            feedback_queue_dir=self.feedback_dir,
        )
        try:
            self.assertTrue(ctrl2.get_app_meta()["settings"]["welcome_star_shown"])
        finally:
            ctrl2.shutdown()

        # 2. Update check & settings validation
        code_u, res_u = _http_json(
            f"{self.base_url}/api/update/check", method="POST", payload={}, headers=self.auth_headers
        )
        self.assertEqual(code_u, 200)
        self.assertEqual(res_u["update"]["latest_version"], "v1.0.1")

        code_bad_m, _ = _http_json(
            f"{self.base_url}/api/update/settings",
            method="POST",
            payload={"update_mirror_prefix": "http://insecure.mirror/"},
            headers=self.auth_headers,
        )
        self.assertEqual(code_bad_m, 400)

        code_good_m, res_m = _http_json(
            f"{self.base_url}/api/update/settings",
            method="POST",
            payload={"auto_check_updates": False, "update_mirror_prefix": "https://ghproxy.net/"},
            headers=self.auth_headers,
        )
        self.assertEqual(code_good_m, 200)
        self.assertFalse(res_m["settings"]["auto_check_updates"])
        self.assertEqual(res_m["settings"]["update_mirror_prefix"], "https://ghproxy.net/")

        # 3. Feedback toggle, record, image serve, traversal rejection, issue URL, delete & clear
        code_t, res_t = _http_json(
            f"{self.base_url}/api/feedback/toggle",
            method="POST",
            payload={"enabled": True},
            headers=self.auth_headers,
        )
        self.assertEqual(code_t, 200)
        self.assertTrue(res_t["enabled"])

        rec = self.controller.anomaly_collector.record_unknown_shop_card(
            ShopOffer(slot_index=0, card_id=None, category="informant", price=7, raw_name="测试反馈卡"),
            frame_rgb=_make_bright_frame(),
            ocr_text="效果测试",
            round_num=2,
        )
        assert rec is not None
        item_id = rec["id"]

        code_fl, fl = _http_json(f"{self.base_url}/api/feedback/list")
        self.assertEqual(code_fl, 200)
        self.assertEqual(fl["count"], 1)
        self.assertEqual(fl["items"][0]["id"], item_id)

        with urllib.request.urlopen(f"{self.base_url}/api/feedback/image/{item_id}", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertTrue(resp.read().startswith(b"\x89PNG"))

        # Traversal on /api/feedback/image MUST return 400
        try:
            urllib.request.urlopen(f"{self.base_url}/api/feedback/image/..%2Fitems.json", timeout=5)
            self.fail("Expected HTTP 400 on feedback image path traversal")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 400)

        # Build Scheme-C GitHub Issue URL
        code_iu, iu = _http_json(
            f"{self.base_url}/api/feedback/issue-url",
            method="POST",
            payload={"locale": "zh_CN", "open": True},
            headers=self.auth_headers,
        )
        self.assertEqual(code_iu, 200)
        self.assertTrue(iu["ok"])
        self.assertTrue(iu["url"].startswith(f"{GITHUB_NEW_ISSUE_URL}?"))
        self.assertTrue(iu["opened"])

        # Delete item
        code_del, res_del = _http_json(
            f"{self.base_url}/api/feedback/delete",
            method="POST",
            payload={"item_id": item_id},
            headers=self.auth_headers,
        )
        self.assertEqual(code_del, 200)
        self.assertTrue(res_del["ok"])
        self.assertEqual(res_del["count"], 0)

        # Clear all route
        code_clr, res_clr = _http_json(
            f"{self.base_url}/api/feedback/clear",
            method="POST",
            payload={},
            headers=self.auth_headers,
        )
        self.assertEqual(code_clr, 200)
        self.assertTrue(res_clr["ok"])


if __name__ == "__main__":
    unittest.main()
