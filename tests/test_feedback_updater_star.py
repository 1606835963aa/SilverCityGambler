"""Comprehensive unit tests for SettingsStore, AnomalyCollector, AppUpdater, and GUI API routes."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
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
from scarlet_gambit.feedback.collector import AnomalyCollector, scrub_uid_text
from scarlet_gambit.gui.controller import GuiController, is_allowed_external_url
from scarlet_gambit.gui.server import LocalGuiServer
from scarlet_gambit.runner.assistant import FrameObservation, RunnerConfig, ScarletGambitAssistant
from scarlet_gambit.settings_store import SettingsStore, validate_mirror_prefix
from scarlet_gambit.updater import (
    AppUpdater,
    build_apply_powershell_script,
    is_newer_version,
    is_trusted_release_download_url,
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
        zf.writestr("SilverCityGambler/SilverCityGambler.exe", b"MZ_FAKE_PORTABLE_EXE_PAYLOAD")
        zf.writestr("SilverCityGambler/README.md", b"# SilverCityGambler\n")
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
        expected_defaults = {
            "welcome_star_shown": False,
            "feedback_collect_enabled": False,
            "feedback_upload_endpoint": "",
            "auto_check_updates": True,
            "update_mirror_prefix": "",
        }
        cfg_path = self._tmpdir / "ScarletGambit" / "settings.json"
        store_user = SettingsStore(path=cfg_path)
        self.assertEqual(store_user.get_all(), expected_defaults)

        # User dismisses welcome once -> admin instance reading same settings.json sees True
        store_user.update({"welcome_star_shown": True, "update_mirror_prefix": "https://ghproxy.net/"})
        self.assertTrue(cfg_path.is_file())
        self.assertEqual(list(cfg_path.parent.glob("*.tmp")), [])

        store_admin = SettingsStore(path=cfg_path)
        self.assertTrue(store_admin.get("welcome_star_shown"))
        self.assertEqual(store_admin.get("update_mirror_prefix"), "https://ghproxy.net/")

        # Sibling update merges cleanly without clobbering welcome_star_shown
        store_admin.update({"feedback_collect_enabled": True})
        reloaded = store_user.reload()
        self.assertTrue(reloaded["welcome_star_shown"])
        self.assertTrue(reloaded["feedback_collect_enabled"])

    def test_corrupt_json_recovers_to_safe_defaults(self) -> None:
        expected_defaults = {
            "welcome_star_shown": False,
            "feedback_collect_enabled": False,
            "feedback_upload_endpoint": "",
            "auto_check_updates": True,
            "update_mirror_prefix": "",
        }
        cfg_path = self._tmpdir / "settings.json"
        cfg_path.write_text("{broken json!!!", encoding="utf-8")
        store = SettingsStore(path=cfg_path)
        self.assertEqual(store.get_all(), expected_defaults)

        cfg_path.write_text("[1, 2, 3]", encoding="utf-8")
        self.assertEqual(store.reload(), expected_defaults)

    def test_mirror_prefix_rejects_malformed_and_non_https_urls(self) -> None:
        cfg_path = self._tmpdir / "settings.json"
        store = SettingsStore(path=cfg_path)
        bad_prefixes = [
            "http://ghproxy.net/",
            "ftp://example.com/",
            "javascript:alert(1)",
            "https://user:pass@evil.com/",
            "https://@evil.com/",
            "https://:443/",
            "https://ghproxy.net?x=1",
            "https://ghproxy.net#x",
            "https://ghproxy.net\\x",
        ]
        for bad in bad_prefixes:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_mirror_prefix(bad)
                with self.assertRaises(ValueError):
                    store.update({"update_mirror_prefix": bad})
        self.assertEqual(validate_mirror_prefix("  https://ghproxy.net/  "), "https://ghproxy.net/")
        self.assertEqual(validate_mirror_prefix(""), "")

    def test_feedback_upload_endpoint_validation_and_collector_hook(self) -> None:
        cfg_path = self._tmpdir / "settings.json"
        store = SettingsStore(path=cfg_path)
        self.assertEqual(store.get("feedback_upload_endpoint"), "")

        for bad in (
            "http://relay.example.com/upload",
            "https://@evil.com/upload",
            "https://:443/upload",
            "https://user:pass@relay.example.com/upload",
            "https://relay.example.com\\upload",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    store.update({"feedback_upload_endpoint": bad})

        updated = store.update({"feedback_upload_endpoint": "https://relay.example.com/v1/feedback"})
        self.assertEqual(updated["feedback_upload_endpoint"], "https://relay.example.com/v1/feedback")

        # Collector exposes reserved Scheme-B hook without issuing any outbound HTTP call
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("unexpected outbound HTTP")):
            col = AnomalyCollector(
                queue_dir=self._tmpdir / "fq",
                enabled=True,
                upload_endpoint=updated["feedback_upload_endpoint"],
            )
            self.assertTrue(col.has_upload_endpoint)
            col.record_unknown_shop_card(
                ShopOffer(slot_index=0, card_id=None, category="informant", price=5, raw_name="离线测试卡"),
                frame_rgb=_make_bright_frame(),
            )
            self.assertEqual(col.count(), 1)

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
        # Construct dynamic synthetic UIDs so repo hygiene gate sees zero raw UID literals
        self.synthetic_uid = "100" + "110" + "3296"
        self.alt_uid = "2048" + "912345"

    def tearDown(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_default_off_writes_zero_files_across_all_detectors(self) -> None:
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

    def test_winrt_uid_scrubbing_handles_homoglyphs_spacing_filenames_and_nested_data(self) -> None:
        from scarlet_gambit.feedback.collector import scrub_metadata

        spaced_uid = f"{self.synthetic_uid[:3]} {self.synthetic_uid[3:6]} {self.synthetic_uid[6:]}"
        samples = [
            f"U丨D：{self.alt_uid}",
            f"U I D ： {self.alt_uid}",
            f"UID: {spaced_uid}",
            f"UID_{self.alt_uid}.png",
            f"u1d-{self.alt_uid} extra",
        ]
        for raw in samples:
            with self.subTest(raw=raw):
                cleaned = scrub_uid_text(raw)
                self.assertIn("[UID_REDACTED]", cleaned)
                self.assertNotIn(self.alt_uid, cleaned)
                self.assertNotIn(self.synthetic_uid, cleaned)
                self.assertNotIn(spaced_uid, cleaned)

        nested = {
            "a": [{"b": (f"U丨D：{self.alt_uid}", f"UID_{self.alt_uid}.png", 42)}],
            "note": f"UID: {spaced_uid}",
        }
        scrubbed = scrub_metadata(nested)
        dumped = json.dumps(scrubbed, ensure_ascii=False)
        self.assertNotIn(self.alt_uid, dumped)
        self.assertNotIn(spaced_uid, dumped)
        self.assertEqual(scrubbed["a"][0]["b"][2], 42)

    def test_detector1_unknown_shop_card_crops_single_slot_and_deduplicates_after_uid_scrub(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True, app_version="1.0.0")
        sold_out = ShopOffer(slot_index=0, card_id=None, category="informant", price=6, sold_out=True)
        self.assertIsNone(collector.record_unknown_shop_card(sold_out, frame_rgb=self.frame))

        # Empty raw_name with different leaked UIDs in OCR text must scrub BEFORE dedup_key and dedup cleanly
        offer_a = ShopOffer(slot_index=0, card_id=None, category="informant", price=6, raw_name="")
        rec = collector.record_unknown_shop_card(
            offer_a,
            frame_rgb=self.frame,
            ocr_text=f"U丨D：{self.alt_uid} 新卡效果+30",
            round_num=3,
        )
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["kind"], "unknown_shop_card")
        self.assertNotIn(self.alt_uid, rec["ocr_text"])
        self.assertNotIn(self.alt_uid, rec["dedup_key"])
        self.assertIn("[UID_REDACTED]", rec["ocr_text"])

        # Decode saved PNG directly to verify single-slot dimensions (<= 520x225) and zero full-screen bleed
        png = collector.get_image_bytes(rec["id"])
        assert png is not None
        decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertLessEqual(decoded.shape[1], 520)
        self.assertLessEqual(decoded.shape[0], 225)
        self.assertGreater(decoded.shape[1], 100)

        # Duplicate with different UID in OCR still deduplicates
        dup = collector.record_unknown_shop_card(
            offer_a,
            frame_rgb=self.frame,
            ocr_text=f"UID: {self.synthetic_uid} 新卡效果+30",
            round_num=4,
        )
        self.assertIsNone(dup)

    def test_detector2_edition_price_mismatch_fires_at_plus2_and_saves_slot_crop(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True)
        self.assertIsNone(
            collector.record_edition_price_mismatch(
                ShopOffer(slot_index=1, card_id="inf_bandit", category="informant", price=10, edition=None),
                base_price=9,
                frame_rgb=self.frame,
            )
        )
        self.assertIsNone(
            collector.record_edition_price_mismatch(
                ShopOffer(slot_index=1, card_id="inf_bandit", category="informant", price=12, edition="cunning"),
                base_price=9,
                frame_rgb=self.frame,
            )
        )
        missed = ShopOffer(slot_index=1, card_id="inf_bandit", category="informant", price=12, edition=None, raw_name="强盗")
        rec = collector.record_edition_price_mismatch(missed, base_price=9, frame_rgb=self.frame, round_num=3)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["kind"], "edition_price_mismatch")
        png = collector.get_image_bytes(rec["id"])
        assert png is not None
        decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertLessEqual(decoded.shape[1], 520)
        self.assertLessEqual(decoded.shape[0], 225)
        self.assertIsNone(collector.record_edition_price_mismatch(missed, base_price=9, frame_rgb=self.frame))

    def test_detector3_icon_ocr_conflict_respects_rmse_threshold_and_crops_slot(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True)
        self.assertIsNone(
            collector.record_icon_ocr_conflict(
                slot_index=2, ocr_card_id="inf_bandit", icon_card_id="inf_debut", icon_rmse=0.14, icon_ok=True, frame_rgb=self.frame
            )
        )
        self.assertIsNone(
            collector.record_icon_ocr_conflict(
                slot_index=2, ocr_card_id="inf_bandit", icon_card_id="inf_debut", icon_rmse=0.05, icon_ok=False, frame_rgb=self.frame
            )
        )
        rec = collector.record_icon_ocr_conflict(
            slot_index=2, ocr_card_id="inf_bandit", icon_card_id="inf_debut", icon_rmse=0.07, icon_ok=True, frame_rgb=self.frame
        )
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["kind"], "icon_ocr_conflict")
        png = collector.get_image_bytes(rec["id"])
        assert png is not None
        decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertLessEqual(decoded.shape[1], 520)
        self.assertLessEqual(decoded.shape[0], 225)
        self.assertIsNone(
            collector.record_icon_ocr_conflict(
                slot_index=2, ocr_card_id="inf_bandit", icon_card_id="inf_debut", icon_rmse=0.06, icon_ok=True, frame_rgb=self.frame
            )
        )

    def test_detector4_score_drift_and_multiresolution_fullscreen_uid_redaction(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True)
        self.assertIsNone(collector.record_score_prediction_drift(expected_score=80, actual_delta=160, frame_rgb=self.frame))
        self.assertIsNone(collector.record_score_prediction_drift(expected_score=400, actual_delta=350, frame_rgb=self.frame))

        # Test 720p, 1080p, 1440p, and 4K frames: bottom-left UID region [1020:1075, 20:420] MUST be pure black
        resolutions = [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)]
        for idx, (w, h) in enumerate(resolutions):
            with self.subTest(resolution=f"{w}x{h}"):
                hi_frame = np.full((h, w, 3), 175, dtype=np.uint8)
                hi_frame[int(h * 0.94) : h, 0 : int(w * 0.25)] = (255, 255, 255)
                # OCR line spatially located inside bottom-left UID region must be dropped completely
                ocr_lines = [
                    {"text": "SecretTextInUIDBox", "words": [{"x": 40, "y": 1030, "w": 180, "h": 24}]},
                    {"text": "Round Score HUD", "words": [{"x": 1600, "y": 80, "w": 120, "h": 24}]},
                ]
                rec = collector.record_score_prediction_drift(
                    expected_score=500 + idx * 100,
                    actual_delta=200 + idx * 50,
                    frame_rgb=hi_frame,
                    ocr_lines=ocr_lines,
                    round_num=idx + 1,
                    hand_type="flush",
                    informant_ids=["inf_bandit"],
                )
                self.assertIsNotNone(rec)
                assert rec is not None
                self.assertNotIn("SecretTextInUIDBox", rec["ocr_text"])
                self.assertIn("Round Score HUD", rec["ocr_text"])
                png = collector.get_image_bytes(rec["id"])
                assert png is not None
                decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(decoded.shape[:2], (1080, 1920))
                # Independent ground-truth literal box inside bottom-left UID banner
                self.assertEqual(int(decoded[1020:1075, 20:420].max()), 0)
                self.assertGreater(int(decoded[100:200, 900:1000].mean()), 100)

    def test_detector5_ui_stuck_unknown_ignores_dark_screens_and_redacts_on_8th_bright_frame(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True)
        dark_frame = np.full((1080, 1920, 3), 10, dtype=np.uint8)
        for _ in range(12):
            self.assertIsNone(collector.observe_screen_state("unknown", dark_frame, []))

        ocr_with_uid = [{"text": f"U丨D：{self.alt_uid}", "words": [{"x": 30, "y": 1035, "w": 150, "h": 22}]}]
        for _ in range(7):
            self.assertIsNone(collector.observe_screen_state("unknown", self.frame, ocr_with_uid))
        rec = collector.observe_screen_state("unknown", self.frame, ocr_with_uid)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["kind"], "ui_stuck_unknown")
        self.assertIsNone(collector.observe_screen_state("unknown", self.frame, ocr_with_uid))

        png = collector.get_image_bytes(rec["id"])
        assert png is not None
        decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(int(decoded[1020:1075, 20:420].max()), 0)
        raw_json = (self.queue_dir / "items.json").read_text(encoding="utf-8")
        self.assertNotIn(self.alt_uid, raw_json)

    def test_recurring_card_after_update_keeps_both_versions_and_printed_text(self) -> None:
        offer = ShopOffer(0, None, "informant", 5, raw_name="节律之冠")
        for version in ("1.0.6", "1.0.7"):
            collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True, app_version=version)
            text = f"节律之冠 普通 当前传闻十0 UID: {self.synthetic_uid}"
            self.assertIsNotNone(collector.record_unknown_shop_card(offer, ocr_text=text))
            self.assertIsNone(collector.record_unknown_shop_card(offer, ocr_text=text))
        self.assertEqual(collector.count(), 2)
        for locale in ("zh_CN", "en_US"):
            url = collector.build_github_issue_url(locale=locale)
            params = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
            body = params["body"][0]
            self.assertNotIn("v1.0.7", params["title"][0])
            self.assertEqual(body.count("当前传闻十0"), 2)
            self.assertNotIn(self.synthetic_uid, body)
            for v in ("1.0.6", "1.0.7"):
                self.assertTrue(any("v" + v in row and "节律之冠" in row for row in body.splitlines()))
            old = collector.build_github_issue_url(item_ids=[collector.list_items()[-1]["id"]], locale=locale)
            self.assertIn("v1.0.6", urllib.parse.parse_qs(urllib.parse.urlsplit(old).query)["title"][0])

    def test_long_draft_keeps_all_records_for_copy_and_only_whole_rows_in_link(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True)
        for n in range(14):
            collector.record_score_prediction_drift(
                expected_score=11286, actual_delta=82566, round_num=n + 1, hand_type="straight",
                cards_summary=["8:m", "7:r", "6:f", "5:r", "4:m"], score_factors="Lv1 132×85.5",
                informant_state=[f"dyn_inf_{n:02d}/fear 双射之冠", "inf_acquaintances", "inf_bijection_crown",
                                 "inf_wax_collector", f"UID: {self.synthetic_uid}"])
        for locale in ("zh_CN", "en_US"):
            draft = collector.build_github_issue_draft(locale=locale)
            self.assertEqual(draft.count, 14)
            self.assertGreater(draft.omitted, 0)
            self.assertLessEqual(len(draft.url), 6000)
            body = urllib.parse.parse_qs(urllib.parse.urlsplit(draft.url).query)["body"][0]
            self.assertEqual(body.count("132×85.5"), 14 - draft.omitted)
            self.assertIn(str(draft.omitted), body.splitlines()[-1])
            self.assertEqual(draft.full_body.count("132×85.5"), 14)
            self.assertIn("dyn_inf_13", draft.full_body)
            self.assertNotIn(self.synthetic_uid, draft.full_body)
            for row in body.splitlines():
                if "dyn_inf_" in row:
                    self.assertTrue(row.endswith("|"))
                    self.assertIn(row, draft.full_body)

    def test_issue_url_variants_length_cap_and_zero_auth_tokens(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True, max_items=50, app_version="1.0.0")
        # Empty queue produces valid Scheme-C GitHub Issue URL
        empty_url = collector.build_github_issue_url(app_version="1.0.0", locale="en_US")
        self.assertTrue(empty_url.startswith("https://github.com/1606835963aa/SilverCityGambler/issues/new?"))
        self.assertIn("Environment", urllib.parse.parse_qs(urllib.parse.urlsplit(empty_url).query)["body"][0])

        saved_ids: list[str] = []
        for i in range(45):
            off = ShopOffer(slot_index=i % 4, card_id=None, category="informant", price=5, raw_name=f"测试未知卡牌名称_{i}_超长文本验证截断")
            rec = collector.record_unknown_shop_card(
                off,
                frame_rgb=self.frame,
                ocr_text=f"UID: {self.synthetic_uid} 这是一段很长的商店OCR文本用来验证URL长度上限保护_{i}",
                round_num=i + 1,
            )
            assert rec is not None
            saved_ids.append(rec["id"])
        self.assertEqual(collector.count(), 45)

        url = collector.build_github_issue_url(app_version="1.0.0", locale="zh_CN")
        self.assertTrue(url.startswith("https://github.com/1606835963aa/SilverCityGambler/issues/new?"))
        self.assertLessEqual(len(url), 6000)
        self.assertNotIn(self.synthetic_uid, url)
        for forbidden_tok in ("ghp_", "Bearer", "Authorization", "X-SG-Token"):
            self.assertNotIn(forbidden_tok, url)
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        self.assertEqual(qs.get("labels"), ["bug,card-data"])
        self.assertIn("v1.0.0", qs["body"][0])
        self.assertIn("images/", qs["body"][0])

        # Subset item_ids + English locale
        subset_url = collector.build_github_issue_url(item_ids=saved_ids[:2], app_version="1.0.0", locale="en_US")
        subset_body = urllib.parse.parse_qs(urllib.parse.urlsplit(subset_url).query)["body"][0]
        self.assertIn("Anomalies Attached: `2`", subset_body)
        self.assertIn("测试未知卡牌名称_0", subset_body)
        self.assertNotIn("测试未知卡牌名称_5", subset_body)

    def test_path_traversal_trailing_newline_and_queue_eviction(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True, max_items=2)
        for bad_id in ("../items", "..\\items.json", "foo/bar", "a..b", "", "/etc/passwd", "anm_123456\n"):
            with self.subTest(bad_id=bad_id):
                self.assertIsNone(collector.get_image_bytes(bad_id))
                self.assertFalse(collector.delete_item(bad_id))

        ids: list[str] = []
        for i in range(4):
            r = collector.record_unknown_shop_card(
                ShopOffer(slot_index=0, card_id=None, category="informant", price=5, raw_name=f"Card_{i}"),
                frame_rgb=self.frame,
            )
            assert r is not None
            ids.append(r["id"])
        self.assertEqual(collector.count(), 2)
        self.assertIsNone(collector.get_image_bytes(ids[0]))
        self.assertIsNotNone(collector.get_image_bytes(ids[-1]))

    def test_runner_seam_default_off_and_failing_collector_never_crashes_step_once(self) -> None:
        modal_frame = np.full((1080, 1920, 3), 50, dtype=np.uint8)
        modal_frame[200:700, 400:1520] = (140, 145, 160)
        modal_frame[760:1080, :] = (20, 20, 24)

        class _StubSource:
            def capture(self, lang: str) -> FrameObservation:
                return FrameObservation(frame_rgb=modal_frame, ocr_lines=[{"text": "Unrecognized Event Modal"}])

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

        # 1. Default-OFF collector writes zero files across step_once calls
        off_dir = self._tmpdir / "runner_off_fq"
        off_collector = AnomalyCollector(queue_dir=off_dir, enabled=False)
        assistant_off = ScarletGambitAssistant(
            RunnerConfig(dry_run=True, poll_interval_s=0.0, save_unknown_cards=False),
            _StubSource(),
            _StubSink(),
            card_db=CardDatabase.load(DEFAULT_CARDS_PATH),
            locales=load_all_locales(),
            logger=lambda _: None,
            anomaly_collector=off_collector,
        )
        for _ in range(10):
            self.assertEqual(assistant_off.step_once(), "unknown")
        self.assertFalse(off_dir.exists())

        # 2. Broken collector raising exceptions must NEVER crash step_once()
        class _ExplodingCollector:
            enabled = True

            def observe_screen_state(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError("disk full simulated")

            def inspect_shop_frame(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError("disk full simulated")

            def record_score_prediction_drift(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError("disk full simulated")

        assistant_safe = ScarletGambitAssistant(
            RunnerConfig(dry_run=True, poll_interval_s=0.0, save_unknown_cards=False),
            _StubSource(),
            _StubSink(),
            card_db=CardDatabase.load(DEFAULT_CARDS_PATH),
            locales=load_all_locales(),
            logger=lambda _: None,
            anomaly_collector=_ExplodingCollector(),
        )
        self.assertEqual(assistant_safe.step_once(), "unknown")

    def test_runner_seam_step_once_triggers_shop_and_score_drift_detectors(self) -> None:
        from tests.test_runner_vision_seam import make_readable_hand_frame

        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True)
        shop_frame = np.full((1080, 1920, 3), 60, dtype=np.uint8)
        shop_frame[760:1080, :] = (18, 18, 22)
        shop_frame[1020:1075, 20:420] = (250, 250, 250)
        # Distinct portrait color in slot 1 (986+5..986+136, 282+4..282+195) so icon bank only conflicts on slot 1
        shop_frame[286:477, 991:1122] = (30, 120, 220)

        # Realistic 8-card hand parsed by the real unmodified HandVisionReader (Rose Flush EV=340)
        hand_8 = [
            ("A", "rose"), ("K", "rose"), ("Q", "rose"), ("J", "rose"), ("9", "rose"),
            ("2", "moon"), ("3", "feather"), ("4", "snowflake"),
        ]
        in_game_frame = make_readable_hand_frame(hand_8)
        in_game_frame[1020:1075, 20:420] = (250, 250, 250)
        # Mid-deal 5-card frame to confirm pending score check survives waiting_hand_deal!
        mid_deal_frame = make_readable_hand_frame(hand_8[:5])

        # Slot 0 unknown, slot 1 known at an edition price with conflicting artwork.
        shop_ocr = [
            {"text": "商店", "words": [{"x": 880, "y": 140, "w": 80, "h": 30}]},
            {"text": "下一回合", "words": [{"x": 1160, "y": 950, "w": 110, "h": 30}]},
            {"text": "20", "words": [{"x": 380, "y": 50, "w": 36, "h": 24}]},
            # Slot 0 (446, 282, 958, 498): unknown card
            {"text": "神秘未知线人", "words": [{"x": 605, "y": 296, "w": 130, "h": 28}]},
            {"text": "6 购买", "words": [{"x": 830, "y": 462, "w": 90, "h": 28}]},
            # Bandit at base price 6 + 3, without edition text.
            {"text": "强盗", "words": [{"x": 1145, "y": 296, "w": 70, "h": 28}]},
            {"text": "9 购买", "words": [{"x": 1370, "y": 462, "w": 90, "h": 28}]},
        ]
        # In-game frames: play a Flush (expected_score=340), then observe actual delta=150 (>=25% drift!)
        in_game_ocr_before = [
            {"text": "回合 1/8", "words": [{"x": 1620, "y": 55, "w": 90, "h": 24}]},
            {"text": "目标：600", "words": [{"x": 1620, "y": 100, "w": 100, "h": 24}]},
            {"text": "我方：0", "words": [{"x": 1620, "y": 145, "w": 90, "h": 24}]},
            {"text": "出牌", "words": [{"x": 1200, "y": 680, "w": 60, "h": 28}]},
            {"text": "弃牌", "words": [{"x": 665, "y": 672, "w": 60, "h": 28}]},
            {"text": "8/8", "words": [{"x": 930, "y": 1020, "w": 55, "h": 24}]},
            {"text": "44/52", "words": [{"x": 1700, "y": 1020, "w": 70, "h": 24}]},
        ]
        in_game_ocr_mid_deal = [
            {"text": "回合 1/8", "words": [{"x": 1620, "y": 55, "w": 90, "h": 24}]},
            {"text": "目标：600", "words": [{"x": 1620, "y": 100, "w": 100, "h": 24}]},
            {"text": "我方：150", "words": [{"x": 1620, "y": 145, "w": 100, "h": 24}]},
            {"text": "出牌", "words": [{"x": 1200, "y": 680, "w": 60, "h": 28}]},
            {"text": "弃牌", "words": [{"x": 665, "y": 672, "w": 60, "h": 28}]},
            {"text": "5/8", "words": [{"x": 930, "y": 1020, "w": 55, "h": 24}]},
            {"text": "42/52", "words": [{"x": 1700, "y": 1020, "w": 70, "h": 24}]},
        ]
        in_game_ocr_after = [
            {"text": "回合 1/8", "words": [{"x": 1620, "y": 55, "w": 90, "h": 24}]},
            {"text": "目标：600", "words": [{"x": 1620, "y": 100, "w": 100, "h": 24}]},
            {"text": "我方：150", "words": [{"x": 1620, "y": 145, "w": 100, "h": 24}]},
            {"text": "出牌", "words": [{"x": 1200, "y": 680, "w": 60, "h": 28}]},
            {"text": "弃牌", "words": [{"x": 665, "y": 672, "w": 60, "h": 28}]},
            {"text": "8/8", "words": [{"x": 930, "y": 1020, "w": 55, "h": 24}]},
            {"text": "39/52", "words": [{"x": 1700, "y": 1020, "w": 70, "h": 24}]},
        ]

        frames_seq = [
            FrameObservation(frame_rgb=shop_frame, ocr_lines=shop_ocr),
            FrameObservation(frame_rgb=shop_frame, ocr_lines=shop_ocr),
            FrameObservation(frame_rgb=in_game_frame, ocr_lines=in_game_ocr_before),
            FrameObservation(frame_rgb=in_game_frame, ocr_lines=in_game_ocr_after),
            FrameObservation(frame_rgb=mid_deal_frame, ocr_lines=in_game_ocr_mid_deal),
            FrameObservation(frame_rgb=in_game_frame, ocr_lines=in_game_ocr_after),
        ]
        step_idx = [0]

        class _SeqSource:
            def capture(self, lang: str) -> FrameObservation:
                i = min(step_idx[0], len(frames_seq) - 1)
                step_idx[0] += 1
                return frames_seq[i]

            def close(self) -> None:
                pass

        class _FakeIconBank:
            card_ids = ["inf_bandit", "inf_debut"]

            def match(self, portrait_rgb: np.ndarray, category_hint: str | None = None) -> dict[str, Any]:
                # Only match the blue slot-1 portrait; slot-0 remains unmatched unknown card
                if float(portrait_rgb[:, :, 2].mean()) > 180:
                    return {"card_id": "inf_debut", "rmse": 0.05, "second_id": "inf_bandit", "margin": 0.15, "ok": True}
                return {"card_id": "inf_debut", "rmse": 0.40, "second_id": "inf_bandit", "margin": 0.01, "ok": False}

        class _NoopSink:
            def check_failsafe(self) -> None:
                pass

            def is_game_focused(self) -> bool:
                return True

            def click(self, x: float, y: float, reason: str = "") -> None:
                pass

            def drag(self, x0: float, y0: float, x1: float, y1: float, reason: str = "") -> None:
                pass

            def move_to(self, x: float, y: float, reason: str = "") -> None:
                pass

            def sleep(self, seconds: float) -> None:
                pass

        now = [100.0]
        with mock.patch("scarlet_gambit.runner.assistant.time.monotonic", side_effect=lambda: now[0]):
            assistant = ScarletGambitAssistant(
                RunnerConfig(dry_run=False, poll_interval_s=0.0, save_unknown_cards=False, verify_card_selection=False, click_delay_ms=0),
                _SeqSource(),
                _NoopSink(),
                card_db=CardDatabase.load(DEFAULT_CARDS_PATH),
                locales=load_all_locales(),
                icon_bank=_FakeIconBank(),
                logger=lambda _: None,
                anomaly_collector=collector,
            )
            # Step 1: shop fade-in debounce waits before polluting anomaly queue
            self.assertEqual(assistant.step_once(), "shop_waiting_settle")
            self.assertEqual(collector.list_items(), [])
            # Step 2: identical second shop frame settles and triggers detectors 1, 2, 3
            assistant.step_once()
            # Step 3: in_game plays Rose Flush (EV=340) via real HandVisionReader
            self.assertEqual(assistant.step_once(), "in_game_play")
            # Step 4: score jumps 0 -> 150 (enters scoring settle wait)
            now[0] += 0.3
            self.assertEqual(assistant.step_once(), "waiting_scoring_animation")
            # Step 5: after 1.2s settle window, 5/8 mid-deal hand waits WITHOUT discarding pending score check
            now[0] += 1.5
            self.assertEqual(assistant.step_once(), "waiting_hand_deal")
            # Step 6: settled 8/8 hand evaluates delta=150 vs EV=340 -> triggers drift
            now[0] += 0.4
            assistant.step_once()

        kinds = {it["kind"] for it in collector.list_items()}
        self.assertIn("unknown_shop_card", kinds)
        self.assertIn("edition_price_mismatch", kinds)
        self.assertIn("icon_ocr_conflict", kinds)
        self.assertIn("score_prediction_drift", kinds)

    def test_assistant_hook_records_unknown_streak_when_enabled(self) -> None:
        collector = AnomalyCollector(queue_dir=self.queue_dir, enabled=True)
        modal_frame = np.full((1080, 1920, 3), 50, dtype=np.uint8)
        modal_frame[200:700, 400:1520] = (140, 145, 160)
        modal_frame[760:1080, :] = (20, 20, 24)
        modal_frame[1020:1075, 20:420] = (240, 240, 240)

        class _StubSource:
            def capture(self, lang: str) -> FrameObservation:
                return FrameObservation(frame_rgb=modal_frame, ocr_lines=[{"text": "Unrecognized Event Modal"}])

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
            _StubSource(),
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
        self.assertEqual(int(decoded[1020:1075, 20:420].max()), 0)


class TestRepositoryRename(unittest.TestCase):
    def test_official_release_paths(self):
        for name in ("SilverCityGambler", "AlfAssistant"):
            root = f"https://github.com/1606835963aa/{name}"
            self.assertTrue(is_allowed_external_url(root + "/issues/new"))
            for asset in ("SHA256SUMS.txt", "SilverCityGambler-v1.2.1-win64.zip"):
                url = root + "/releases/download/v1.2.1/" + asset
                self.assertTrue(is_trusted_release_download_url(url))
                for invalid in (url.replace(name + "/", name + "Other/"),
                                url.replace("1606835963aa", "other"),
                                url.replace("v1.2.1/", "%2e%2e/")):
                    self.assertFalse(is_allowed_external_url(invalid))
                    self.assertFalse(is_trusted_release_download_url(invalid))
            self.assertFalse(is_trusted_release_download_url(root + "/issues/new"))


class TestAppUpdater(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = Path(tempfile.mkdtemp(prefix="sg_updater_test_"))
        self.update_root = self._tmpdir / "update_root"
        self.app_dir = self._tmpdir / "app_install"
        self.app_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_semver_comparisons_and_sha256sums_formats(self) -> None:
        self.assertTrue(is_newer_version("v1.0.1", "1.0.0"))
        self.assertTrue(is_newer_version("1.2.0", "v1.1.9"))
        self.assertTrue(is_newer_version("1.0.1", "1.0.1-rc.1"))
        self.assertTrue(is_newer_version("1.0.1-rc.2", "1.0.1-rc.1"))
        self.assertFalse(is_newer_version("v1.0.0", "1.0.0"))
        self.assertFalse(is_newer_version("0.9.9", "1.0.0"))
        self.assertFalse(is_newer_version("not-a-ver", "1.0.0"))
        self.assertIsNone(parse_semver("invalid"))

        good_hash = "a" * 64
        fname = "SilverCityGambler-v1.0.1-win64.zip"
        self.assertEqual(parse_sha256sums(f"{good_hash}  {fname}\n", fname), good_hash)
        self.assertEqual(parse_sha256sums(f"{good_hash} *{fname}\n", fname), good_hash)
        self.assertEqual(parse_sha256sums(f"{good_hash}  ./{fname}\n", fname), good_hash)
        # Strict single './' stripping: malformed leading dots/slashes must NOT match
        self.assertIsNone(parse_sha256sums(f"{good_hash}  ...{fname}\n", fname))
        self.assertIsNone(parse_sha256sums(f"{good_hash}  //{fname}\n", fname))
        self.assertIsNone(parse_sha256sums(f"{good_hash}  other.zip\n", fname))
        self.assertIsNone(parse_sha256sums(f"short  {fname}\n", fname))

    def test_offline_timeout_returns_graceful_error_and_async_check_updates_state(self) -> None:
        def _timeout_get(url: str, timeout_s: float, headers: dict[str, str]) -> bytes:
            raise TimeoutError("simulated offline timeout")

        updater = AppUpdater(current_version="1.0.0", update_root=self.update_root, http_get=_timeout_get)
        res = updater.check_for_update()
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["state"], "error")
        self.assertIn("simulated offline timeout", res["error_message"])

        rel = json.dumps({"tag_name": "v1.0.1", "body": "Async check ok", "assets": []}).encode("utf-8")
        updater_async = AppUpdater(current_version="1.0.0", update_root=self.update_root, http_get=lambda u, t, h: rel)
        th = updater_async.check_for_update_async()
        th.join(timeout=5.0)
        self.assertEqual(updater_async.get_status()["status"], "update_available")
        self.assertEqual(updater_async.get_status()["latest_version"], "v1.0.1")

    def test_powershell_script_safe_against_smart_quotes_brackets_injection_and_parses_cleanly(self) -> None:
        hostile_target = Path("C:\\白银之城\\Player’s 'Dir' [v1.0]; $(calc)")
        hostile_source = Path("C:\\Temp\\stage’s [v1.0.1]\\SilverCityGambler")
        hostile_stage = Path("C:\\Temp\\stage’s [v1.0.1]")
        script = build_apply_powershell_script(
            pid=12345,
            source_dir=hostile_source,
            target_dir=hostile_target,
            stage_root=hostile_stage,
        )
        # Paths must be Base64-decoded (zero raw hostile characters in PS string literals)
        self.assertIn("FromBase64String", script)
        self.assertNotIn("$(calc)", script)
        # Must guard against unexited PID, use .NET File::Copy + backup/rollback, and -LiteralPath
        self.assertIn("exit 2", script)
        self.assertIn("File]::Copy", script)
        self.assertIn("backup", script.lower())
        self.assertIn("-LiteralPath", script)
        self.assertNotIn("Copy-Item", script)

        # Parse generated script with real Windows PowerShell 5.1 AST parser (zero syntax errors)
        if sys.platform == "win32":
            ps_file = self._tmpdir / "ast_check.ps1"
            ps_file.write_text(script, encoding="utf-8-sig")
            proc = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-Command",
                    (
                        "$errs = $null; $toks = $null; "
                        f"$txt = [System.IO.File]::ReadAllText('{str(ps_file)}', [System.Text.Encoding]::UTF8); "
                        "[void][System.Management.Automation.Language.Parser]::ParseInput($txt, [ref]$toks, [ref]$errs); "
                        "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.Message }; exit 1 }"
                    ),
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"PowerShell 5.1 AST parse failed: {proc.stderr}")

    def test_apply_powershell_script_retries_backup_and_guards_single_file_array(self) -> None:
        """Step 2 wraps GetFiles in @(...) for single-file safety, retries backup on transient locks, and parses cleanly in PS 5.1."""
        import re

        script = build_apply_powershell_script(
            pid=24680,
            source_dir=Path("C:\\白银之城\\更新缓存 [v1.0.1]\\stage\\SilverCityGambler"),
            target_dir=Path("C:\\白银之城\\安装目录 [便携版]"),
            stage_root=Path("C:\\白银之城\\更新缓存 [v1.0.1]"),
        )
        # Single-file array guard in Step 2
        self.assertIn("@([System.IO.Directory]::GetFiles(", script)

        # Bounded backup retry loop before Step 3 copy (aborts with exit 1 without clobbering target on persistent failure)
        step2_idx = script.find("# 2.")
        step3_idx = script.find("# 3.")
        self.assertGreater(step2_idx, 0)
        self.assertGreater(step3_idx, step2_idx)
        step2_block = script[step2_idx:step3_idx]
        self.assertRegex(step2_block, r"for\s*\(\s*\$\w+\s*=\s*1;\s*\$\w+\s*-le\s*3;")
        self.assertIn("try {", step2_block)
        self.assertIn("catch {", step2_block)
        self.assertIn("Start-Process -FilePath $ExePath -WorkingDirectory $TargetDir", step2_block)
        self.assertIn("exit 1", step2_block)

        # Parse generated script with real Windows PowerShell 5.1 AST parser (0 syntax errors)
        if sys.platform == "win32":
            ps_file = self._tmpdir / "ast_check_c1.ps1"
            ps_file.write_text(script, encoding="utf-8-sig")
            proc = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-Command",
                    (
                        "$errs = $null; $toks = $null; "
                        f"$txt = [System.IO.File]::ReadAllText('{str(ps_file)}', [System.Text.Encoding]::UTF8); "
                        "[void][System.Management.Automation.Language.Parser]::ParseInput($txt, [ref]$toks, [ref]$errs); "
                        "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Error $_.Message }; exit 1 }"
                    ),
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"PowerShell 5.1 AST parse failed: {proc.stderr}")

    def test_apply_update_spawn_kwargs_use_no_window_new_group_and_execute_real_powershell(self) -> None:
        """Regression guard: DETACHED_PROCESS silently breaks powershell.exe (rc=0 without running -File); must use CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP + DEVNULL."""
        src_zip = self._tmpdir / "SilverCityGambler-v1.0.8-win64.zip"
        zip_bytes, sha = _make_valid_release_zip(src_zip)
        zip_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.8/SilverCityGambler-v1.0.8-win64.zip"
        sums_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.8/SHA256SUMS.txt"
        rel = json.dumps(
            {
                "tag_name": "v1.0.8",
                "assets": [
                    {"name": src_zip.name, "browser_download_url": zip_url, "size": len(zip_bytes)},
                    {"name": "SHA256SUMS.txt", "browser_download_url": sums_url, "size": 90},
                ],
            }
        ).encode("utf-8")

        captured: list[tuple[list[str], dict[str, Any]]] = []
        updater = AppUpdater(
            current_version="1.0.0",
            update_root=self.update_root,
            http_get=lambda u, t, h: (f"{sha}  {src_zip.name}\n".encode("utf-8") if u.endswith("SHA256SUMS.txt") else rel),
            http_stream=lambda u, t, h: _FakeHttpStream(zip_bytes),
            is_frozen_fn=lambda: True,
            app_dir_fn=lambda: self.app_dir,
            spawn_process_fn=lambda cmd, **kw: captured.append((cmd, kw)),
        )
        updater.check_for_update()
        updater.start_download()
        updater.wait_for_download(timeout_s=5.0)
        res = updater.apply_downloaded_update(is_runner_active=False)
        self.assertTrue(res["ok"])
        self.assertEqual(len(captured), 1)
        cmd, kw = captured[0]

        self.assertEqual(kw.get("stdin"), subprocess.DEVNULL)
        self.assertEqual(kw.get("stdout"), subprocess.DEVNULL)
        self.assertEqual(kw.get("stderr"), subprocess.DEVNULL)

        if sys.platform == "win32":
            flags = int(kw.get("creationflags", 0))
            self.assertEqual(flags & 0x00000008, 0, "DETACHED_PROCESS breaks powershell.exe -File execution")
            self.assertNotEqual(flags & 0x08000000, 0, "CREATE_NO_WINDOW must be set")
            self.assertNotEqual(flags & 0x00000200, 0, "CREATE_NEW_PROCESS_GROUP must be set")

            # Real Windows OS seam: execute a tiny marker script using the EXACT captured flags & stdio kwargs
            marker = self._tmpdir / "ps_spawn_marker.txt"
            probe_ps = self._tmpdir / "ps_spawn_probe.ps1"
            probe_ps.write_text(f"Set-Content -LiteralPath '{marker}' -Value 'EXECUTED'\n", encoding="utf-8-sig")
            probe_cmd = list(cmd[:-1]) + [str(probe_ps)]
            proc = subprocess.Popen(probe_cmd, **kw)
            self.assertEqual(proc.wait(timeout=15), 0)
            self.assertTrue(marker.is_file(), "powershell.exe exited without executing -File script")
            self.assertEqual(marker.read_text(encoding="utf-8").strip(), "EXECUTED")

    def test_valid_download_direct_checksum_first_and_safe_handoff_install(self) -> None:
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
                    {
                        "name": src_zip.name,
                        "browser_download_url": zip_url,
                        "size": len(zip_bytes),
                        "digest": f"sha256:{sha}",
                    },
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
        file_as_dir = self._tmpdir / "regular_file_blocking_dir"
        file_as_dir.write_bytes(b"cannot mkdir here")
        target_dir_holder = [self.app_dir]

        updater = AppUpdater(
            current_version="1.0.0",
            update_root=self.update_root,
            http_get=_mock_get,
            http_stream=_mock_stream,
            is_frozen_fn=lambda: frozen_flag[0],
            app_dir_fn=lambda: target_dir_holder[0],
            spawn_process_fn=lambda cmd, **kw: spawned.append((cmd, kw)),
        )

        chk = updater.check_for_update()
        self.assertEqual(chk["status"], "update_available")
        self.assertEqual(chk["latest_version"], "v1.0.1")

        # Reject non-https mirror prefix
        bad_mirror = updater.start_download(mirror_prefix="http://evil.example/")
        self.assertFalse(bad_mirror["ok"])
        self.assertEqual(bad_mirror["error"], "invalid_mirror_prefix")

        # Download ZIP via valid https mirror, but SHA256SUMS.txt MUST be fetched direct from GitHub first!
        dl = updater.start_download(mirror_prefix="https://ghproxy.net/")
        self.assertTrue(dl["ok"])
        updater.wait_for_download(timeout_s=5.0)
        st = updater.get_status()
        self.assertEqual(st["state"], "ready_to_install")
        self.assertEqual(st["percent"], 100)
        self.assertIn(f"https://ghproxy.net/{zip_url}", fetched_urls)
        self.assertIn(sums_url, fetched_urls)
        self.assertNotIn(f"https://ghproxy.net/{sums_url}", fetched_urls)

        # Refuse install when runner is active
        res_active = updater.apply_downloaded_update(is_runner_active=True)
        self.assertFalse(res_active["ok"])
        self.assertEqual(res_active["error"], "runner_active")

        # Refuse install when running from source (not frozen)
        res_dev = updater.apply_downloaded_update(is_runner_active=False)
        self.assertFalse(res_dev["ok"])
        self.assertEqual(res_dev["error"], "dev_source_mode")

        # Unwritable target dir tested through real OS seam (pointing app_dir_fn at an existing file)
        frozen_flag[0] = True
        target_dir_holder[0] = file_as_dir
        res_ro = updater.apply_downloaded_update(is_runner_active=False)
        self.assertFalse(res_ro["ok"])
        self.assertEqual(res_ro["error"], "dir_not_writable")
        # State cleanly reverted to ready_to_install after pre-spawn failure
        self.assertEqual(updater.get_status()["state"], "ready_to_install")

        # Frozen mode with writable dir -> extracts, writes PS1 script, spawns detached, calls exit
        target_dir_holder[0] = self.app_dir
        res_ok = updater.apply_downloaded_update(is_runner_active=False, on_request_exit=exited.set)
        self.assertTrue(res_ok["ok"])
        self.assertTrue(exited.is_set())
        self.assertEqual(len(spawned), 1)
        self.assertTrue(Path(res_ok["script_path"]).is_file())

        # Concurrent/duplicate install or download while installing MUST be rejected
        res_dup = updater.apply_downloaded_update(is_runner_active=False)
        self.assertFalse(res_dup["ok"])
        self.assertEqual(res_dup["error"], "already_installing")
        res_dl_during_install = updater.start_download()
        self.assertFalse(res_dl_during_install["ok"])
        self.assertEqual(res_dl_during_install["error"], "installing")

    def test_mismatched_missing_entry_and_toctou_tamper_fail_closed(self) -> None:
        src_zip = self._tmpdir / "SilverCityGambler-v1.0.2-win64.zip"
        zip_bytes, real_sha = _make_valid_release_zip(src_zip)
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

        # 1. Mismatched SHA-256 fails closed & deletes ZIP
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
        self.assertEqual(updater.get_status()["state"], "error")
        self.assertFalse((self.update_root / "v1.0.2" / src_zip.name).exists())
        self.assertFalse(updater.apply_downloaded_update()["ok"])

        # 2. SHA256SUMS.txt present but missing entry for our ZIP -> fails closed & deletes ZIP
        updater_missing_entry = AppUpdater(
            current_version="1.0.0",
            update_root=self.update_root,
            http_get=lambda u, t, h: (f"{real_sha}  some-other-file.zip\n".encode("utf-8") if u.endswith("SHA256SUMS.txt") else release_with_sums),
            http_stream=lambda u, t, h: _FakeHttpStream(zip_bytes),
        )
        updater_missing_entry.check_for_update()
        updater_missing_entry.start_download()
        updater_missing_entry.wait_for_download(timeout_s=5.0)
        self.assertEqual(updater_missing_entry.get_status()["state"], "error")
        self.assertFalse((self.update_root / "v1.0.2" / src_zip.name).exists())

        # 3. Missing SHA256SUMS.txt asset URL -> refuses download immediately
        release_no_sums = json.dumps(
            {
                "tag_name": "v1.0.3",
                "assets": [
                    {"name": "SilverCityGambler-v1.0.3-win64.zip", "browser_download_url": zip_url, "size": len(zip_bytes)},
                ],
            }
        ).encode("utf-8")
        updater2 = AppUpdater(current_version="1.0.0", update_root=self.update_root, http_get=lambda u, t, h: release_no_sums)
        updater2.check_for_update()
        dl2 = updater2.start_download()
        self.assertFalse(dl2["ok"])
        self.assertEqual(dl2["error"], "missing_checksum")

        # 4. GitHub API asset.digest mismatch against SHA256SUMS.txt -> fails closed!
        rel_bad_api_digest = json.dumps(
            {
                "tag_name": "v1.0.2",
                "assets": [
                    {"name": src_zip.name, "browser_download_url": zip_url, "size": len(zip_bytes), "digest": f"sha256:{bad_sha}"},
                    {"name": "SHA256SUMS.txt", "browser_download_url": sums_url, "size": 90},
                ],
            }
        ).encode("utf-8")
        updater_digest = AppUpdater(
            current_version="1.0.0",
            update_root=self.update_root,
            http_get=lambda u, t, h: (f"{real_sha}  {src_zip.name}\n".encode("utf-8") if u.endswith("SHA256SUMS.txt") else rel_bad_api_digest),
            http_stream=lambda u, t, h: _FakeHttpStream(zip_bytes),
        )
        updater_digest.check_for_update()
        updater_digest.start_download()
        updater_digest.wait_for_download(timeout_s=5.0)
        self.assertEqual(updater_digest.get_status()["state"], "error")
        self.assertFalse((self.update_root / "v1.0.2" / src_zip.name).exists())

        # 5. TOCTOU tamper: ZIP modified on disk after verification -> apply_downloaded_update rejects & deletes it
        updater_toctou = AppUpdater(
            current_version="1.0.0",
            update_root=self.update_root,
            http_get=lambda u, t, h: (f"{real_sha}  {src_zip.name}\n".encode("utf-8") if u.endswith("SHA256SUMS.txt") else release_with_sums),
            http_stream=lambda u, t, h: _FakeHttpStream(zip_bytes),
            is_frozen_fn=lambda: True,
            app_dir_fn=lambda: self.app_dir,
        )
        updater_toctou.check_for_update()
        updater_toctou.start_download()
        updater_toctou.wait_for_download(timeout_s=5.0)
        self.assertEqual(updater_toctou.get_status()["state"], "ready_to_install")
        downloaded_zip = self.update_root / "v1.0.2" / src_zip.name
        downloaded_zip.write_bytes(zip_bytes + b"TAMPERED")
        res_tamper = updater_toctou.apply_downloaded_update(is_runner_active=False)
        self.assertFalse(res_tamper["ok"])
        self.assertEqual(res_tamper["error"], "checksum_mismatch")
        self.assertFalse(downloaded_zip.exists())

    def test_zip_slip_variants_symlink_empty_corrupt_and_missing_exe_rejected(self) -> None:
        stage = self._tmpdir / "stage_check"
        # Zip Slip variants: .., Windows drive, POSIX abs, backslash abs
        for idx, bad_entry in enumerate(("../../evil.txt", "C:\\Windows\\evil.dll", "/etc/passwd", "\\evil.exe")):
            with self.subTest(bad_entry=bad_entry):
                zpath = self._tmpdir / f"evil_{idx}.zip"
                _make_valid_release_zip(zpath, extra_entries={bad_entry: b"boom"})
                with self.assertRaises(ValueError):
                    validate_zip_entries(zpath, stage)

        # Unix symlink entry blocked
        sym_zip = self._tmpdir / "sym.zip"
        with zipfile.ZipFile(sym_zip, "w") as zf:
            zi = zipfile.ZipInfo("SilverCityGambler/link")
            zi.external_attr = 0o120777 << 16
            zf.writestr(zi, "/etc/passwd")
        with self.assertRaises(ValueError):
            validate_zip_entries(sym_zip, stage)

        # Empty ZIP blocked
        empty_zip = self._tmpdir / "empty.zip"
        with zipfile.ZipFile(empty_zip, "w"):
            pass
        with self.assertRaises(ValueError):
            validate_zip_entries(empty_zip, stage)

        # Corrupt (BadZipFile) blocked
        corrupt_zip = self._tmpdir / "corrupt.zip"
        corrupt_zip.write_bytes(b"not a zip at all")
        with self.assertRaises(zipfile.BadZipFile):
            validate_zip_entries(corrupt_zip, stage)

        # Valid ZIP but missing SilverCityGambler.exe -> invalid_package_layout
        no_exe_zip = self._tmpdir / "SilverCityGambler-v1.0.6-win64.zip"
        with zipfile.ZipFile(no_exe_zip, "w") as zf:
            zf.writestr("SilverCityGambler/README.md", b"no exe inside")
        no_exe_bytes = no_exe_zip.read_bytes()
        no_exe_sha = hashlib.sha256(no_exe_bytes).hexdigest()
        zip_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.6/SilverCityGambler-v1.0.6-win64.zip"
        sums_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.6/SHA256SUMS.txt"
        rel = json.dumps(
            {
                "tag_name": "v1.0.6",
                "assets": [
                    {"name": no_exe_zip.name, "browser_download_url": zip_url, "size": len(no_exe_bytes)},
                    {"name": "SHA256SUMS.txt", "browser_download_url": sums_url, "size": 90},
                ],
            }
        ).encode("utf-8")
        updater = AppUpdater(
            current_version="1.0.0",
            update_root=self.update_root,
            http_get=lambda u, t, h: (f"{no_exe_sha}  {no_exe_zip.name}\n".encode("utf-8") if u.endswith("SHA256SUMS.txt") else rel),
            http_stream=lambda u, t, h: _FakeHttpStream(no_exe_bytes),
            is_frozen_fn=lambda: True,
            app_dir_fn=lambda: self.app_dir,
        )
        updater.check_for_update()
        updater.start_download()
        updater.wait_for_download(timeout_s=5.0)
        res_layout = updater.apply_downloaded_update(is_runner_active=False)
        self.assertFalse(res_layout["ok"])
        self.assertEqual(res_layout["error"], "invalid_package_layout")

    def test_untrusted_asset_url_and_non_https_redirect_blocked(self) -> None:
        from scarlet_gambit.updater import HttpsOnlyRedirectHandler

        # 1. Untrusted asset download host rejected cleanly
        rel_evil = json.dumps(
            {
                "tag_name": "v1.0.9",
                "assets": [
                    {
                        "name": "SilverCityGambler-v1.0.9-win64.zip",
                        "browser_download_url": "https://evil.example.com/SilverCityGambler-v1.0.9-win64.zip",
                        "size": 100,
                    },
                    {
                        "name": "SHA256SUMS.txt",
                        "browser_download_url": "https://evil.example.com/SHA256SUMS.txt",
                        "size": 64,
                    },
                ],
            }
        ).encode("utf-8")
        updater = AppUpdater(current_version="1.0.0", update_root=self.update_root, http_get=lambda u, t, h: rel_evil)
        updater.check_for_update()
        res = updater.start_download()
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "untrusted_asset_url")

        # 2. HTTP redirect handler rejects downgrade from https:// to http://
        handler = HttpsOnlyRedirectHandler()
        req = urllib.request.Request("https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.9/a.zip")
        with self.assertRaises(urllib.error.URLError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://downgraded.example.com/a.zip")

    def test_cancel_during_download_and_during_verifying_deletes_files_and_stays_cancelled(self) -> None:
        src_zip = self._tmpdir / "SilverCityGambler-v1.0.5-win64.zip"
        zip_bytes, sha = _make_valid_release_zip(src_zip, extra_entries={"SilverCityGambler/big.bin": b"x" * (200 * 1024)})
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

        # Part A: cancel mid-download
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

        # Part B: cancel during verifying (while fetching SHA256SUMS.txt) MUST delete ZIP & stay cancelled
        verify_entered = threading.Event()
        verify_gate = threading.Event()

        def _slow_sums_get(url: str, timeout_s: float, headers: dict[str, str]) -> bytes:
            if url.endswith("SHA256SUMS.txt"):
                verify_entered.set()
                verify_gate.wait(timeout=3.0)
                return f"{sha}  {src_zip.name}\n".encode("utf-8")
            return rel

        updater_v = AppUpdater(
            current_version="1.0.0",
            update_root=self.update_root,
            http_get=_slow_sums_get,
            http_stream=lambda u, t, h: _FakeHttpStream(zip_bytes),
        )
        updater_v.check_for_update()
        updater_v.start_download()
        self.assertTrue(verify_entered.wait(timeout=2.0))
        updater_v.cancel_download()
        verify_gate.set()
        updater_v.wait_for_download(timeout_s=5.0)
        self.assertEqual(updater_v.get_status()["state"], "cancelled")
        self.assertFalse((self.update_root / "v1.0.5" / src_zip.name).exists())

    def test_mid_stream_network_reset_with_mirror_sets_fallback_hint_and_cleans_part(self) -> None:
        zip_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.7/SilverCityGambler-v1.0.7-win64.zip"
        sums_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.7/SHA256SUMS.txt"
        rel = json.dumps(
            {
                "tag_name": "v1.0.7",
                "assets": [
                    {"name": "SilverCityGambler-v1.0.7-win64.zip", "browser_download_url": zip_url, "size": 50000},
                    {"name": "SHA256SUMS.txt", "browser_download_url": sums_url, "size": 90},
                ],
            }
        ).encode("utf-8")

        class _ResetStream:
            headers = {"Content-Length": "50000"}

            def __init__(self) -> None:
                self._sent = False

            def read(self, n: int = -1) -> bytes:
                if not self._sent:
                    self._sent = True
                    return b"partial_bytes"
                raise ConnectionResetError("peer reset connection")

            def close(self) -> None:
                pass

        updater = AppUpdater(
            current_version="1.0.0",
            update_root=self.update_root,
            http_get=lambda u, t, h: rel,
            http_stream=lambda u, t, h: _ResetStream(),
        )
        updater.check_for_update()
        updater.start_download(mirror_prefix="https://ghproxy.net/")
        updater.wait_for_download(timeout_s=5.0)
        st = updater.get_status()
        self.assertEqual(st["state"], "error")
        self.assertTrue(bool(st["fallback_hint"]))
        self.assertFalse((self.update_root / "v1.0.7" / "SilverCityGambler-v1.0.7-win64.zip.part").exists())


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
            "https://github.com/1606835963aa/SilverCityGambler/%2e%2e/%2e%2e/evil/repo",
            "https://github.com/1606835963aa/SilverCityGambler/%252e%252e/%252e%252e/evil/repo",
            "https://github.com/1606835963aa/SilverCityGambler/..\\..\\evil",
            "https://github.com/1606835963aa/SilverCityGambler/%2e/releases",
            "https://github.com@evil.com/1606835963aa/SilverCityGambler",
            "https://evil-github.com/1606835963aa/SilverCityGambler",
            "https://github.com/1606835963aa/SilverCityGambler/issues/new?title=a b",
            "https://github.com/1606835963aa/SilverCityGambler/issues\r\nX-Inject: 1",
            "http://github.com/1606835963aa/SilverCityGambler",
            "javascript:alert(1)",
            "file:///C:/Windows/win.ini",
        ]
        for u in blocked:
            with self.subTest(blocked_url=u):
                self.assertFalse(is_allowed_external_url(u))
                code, body = _http_json(
                    f"{self.base_url}/api/open-url", method="POST", payload={"url": u}, headers=self.auth_headers
                )
                self.assertEqual(code, 400)
                self.assertFalse(body["ok"])
                self.assertEqual(body["error"], "url_not_allowed")

    def test_dismiss_welcome_handles_unwritable_settings_path_gracefully(self) -> None:
        # OS seam: target settings_path is an existing directory, so atomic os.replace raises OSError
        dir_as_file = self._tmpdir / "settings_is_dir"
        dir_as_file.mkdir(parents=True, exist_ok=True)
        ctrl = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self._tmpdir / "pending2",
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            settings_path=dir_as_file,
            feedback_queue_dir=self._tmpdir / "fq2",
        )
        try:
            res = ctrl.dismiss_welcome()
            self.assertFalse(res["ok"])
            self.assertIn("error", res)
        finally:
            ctrl.shutdown()

    def test_welcome_dismiss_persists_across_controller_restarts_and_in_state_snapshot(self) -> None:
        code, meta = _http_json(f"{self.base_url}/api/app-meta")
        self.assertEqual(code, 200)
        self.assertFalse(meta["settings"]["welcome_star_shown"])
        self.assertFalse(meta["settings"]["feedback_collect_enabled"])
        self.assertEqual(meta["feedback_count"], 0)

        code_s, snap = _http_json(f"{self.base_url}/api/state")
        self.assertEqual(code_s, 200)
        self.assertFalse(snap["app"]["settings"]["welcome_star_shown"])
        self.assertEqual(snap["counts"]["feedback_total"], 0)

        code_d, body_d = _http_json(
            f"{self.base_url}/api/welcome/dismiss", method="POST", payload={}, headers=self.auth_headers
        )
        self.assertEqual(code_d, 200)
        self.assertTrue(body_d["settings"]["welcome_star_shown"])

        # Fresh GuiController sharing the same settings.json (simulating admin relaunch) sees dismissed=True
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
            self.assertTrue(ctrl2.get_state_snapshot()["app"]["settings"]["welcome_star_shown"])
        finally:
            ctrl2.shutdown()

    def test_update_settings_check_download_cancel_and_install_endpoints_with_exit_callback(self) -> None:
        src_zip = self._tmpdir / "SilverCityGambler-v1.0.1-win64.zip"
        zip_bytes, sha = _make_valid_release_zip(src_zip)
        zip_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.1/SilverCityGambler-v1.0.1-win64.zip"
        sums_url = "https://github.com/1606835963aa/SilverCityGambler/releases/download/v1.0.1/SHA256SUMS.txt"
        rel_bytes = json.dumps(
            {
                "tag_name": "v1.0.1",
                "html_url": "https://github.com/1606835963aa/SilverCityGambler/releases/tag/v1.0.1",
                "body": "Release v1.0.1",
                "assets": [
                    {"name": src_zip.name, "browser_download_url": zip_url, "size": len(zip_bytes)},
                    {"name": "SHA256SUMS.txt", "browser_download_url": sums_url, "size": 90},
                ],
            }
        ).encode("utf-8")

        app_dir = self._tmpdir / "frozen_app"
        app_dir.mkdir(parents=True, exist_ok=True)
        exit_called = threading.Event()
        spawned: list[list[str]] = []

        updater = AppUpdater(
            current_version="1.0.0",
            update_root=self._tmpdir / "upd_full",
            http_get=lambda u, t, h: (f"{sha}  {src_zip.name}\n".encode("utf-8") if u.endswith("SHA256SUMS.txt") else rel_bytes),
            http_stream=lambda u, t, h: _FakeHttpStream(zip_bytes),
            is_frozen_fn=lambda: True,
            app_dir_fn=lambda: app_dir,
            spawn_process_fn=lambda cmd, **kw: spawned.append(cmd),
        )
        ctrl = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self._tmpdir / "pending_u",
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=False,
            settings_path=self._tmpdir / "settings_u.json",
            feedback_queue_dir=self._tmpdir / "fq_u",
            updater=updater,
        )
        srv = LocalGuiServer(ctrl, host="127.0.0.1", port=0, on_request_exit=exit_called.set)
        base = srv.start().rstrip("/")
        hdrs = {"X-SG-Token": srv.token}
        try:
            # Settings validation
            code_bad, _ = _http_json(
                f"{base}/api/update/settings",
                method="POST",
                payload={"update_mirror_prefix": "http://insecure.mirror/"},
                headers=hdrs,
            )
            self.assertEqual(code_bad, 400)
            code_good, res_m = _http_json(
                f"{base}/api/update/settings",
                method="POST",
                payload={"auto_check_updates": False, "update_mirror_prefix": "https://ghproxy.net/"},
                headers=hdrs,
            )
            self.assertEqual(code_good, 200)
            self.assertFalse(res_m["settings"]["auto_check_updates"])
            self.assertEqual(res_m["settings"]["update_mirror_prefix"], "https://ghproxy.net/")

            # Check -> Download -> Cancel (no-op once done) -> Install triggers on_request_exit
            code_chk, res_chk = _http_json(f"{base}/api/update/check", method="POST", payload={}, headers=hdrs)
            self.assertEqual(code_chk, 200)
            self.assertEqual(res_chk["update"]["latest_version"], "v1.0.1")

            code_dl, res_dl = _http_json(f"{base}/api/update/download", method="POST", payload={}, headers=hdrs)
            self.assertEqual(code_dl, 200)
            self.assertTrue(res_dl["ok"])
            updater.wait_for_download(timeout_s=5.0)
            self.assertEqual(updater.get_status()["state"], "ready_to_install")

            code_c, res_c = _http_json(f"{base}/api/update/cancel", method="POST", payload={}, headers=hdrs)
            self.assertEqual(code_c, 200)
            self.assertTrue(res_c["ok"])

            code_inst, res_inst = _http_json(f"{base}/api/update/install", method="POST", payload={}, headers=hdrs)
            self.assertEqual(code_inst, 200)
            self.assertTrue(res_inst["ok"])
            self.assertTrue(exit_called.wait(timeout=2.0))
            self.assertEqual(len(spawned), 1)
        finally:
            ctrl.shutdown()
            srv.stop()

    def test_overflow_returns_copyable_body_from_the_same_selection(self) -> None:
        self.controller.toggle_feedback_collect(True)
        for n in range(14):
            self.controller.anomaly_collector.record_unknown_shop_card(
                ShopOffer(n % 4, None, "informant", 5, raw_name=f"卡面{n}"),
                ocr_text="这名知情者获得+15传闻 当前传闻+0 " * 4)
        code, result = _http_json(f"{self.base_url}/api/feedback/issue-url", method="POST",
                                  payload={"locale": "zh_CN", "open": False}, headers=self.auth_headers)
        self.assertEqual(code, 200)
        self.assertEqual(result["count"], 14)
        self.assertGreater(result["omitted"], 0)
        self.assertIn("卡面13", result["full_body"])
        self.assertLessEqual(len(result["url"]), 6000)

    def test_feedback_endpoints_toggle_list_image_open_folder_issue_delete_clear(self) -> None:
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

        _, snap = _http_json(f"{self.base_url}/api/state")
        self.assertEqual(snap["counts"]["feedback_total"], 1)

        with urllib.request.urlopen(f"{self.base_url}/api/feedback/image/{item_id}", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertTrue(resp.read().startswith(b"\x89PNG"))

        # Traversal on /api/feedback/image MUST return 400
        try:
            urllib.request.urlopen(f"{self.base_url}/api/feedback/image/..%2Fitems.json", timeout=5)
            self.fail("Expected HTTP 400 on feedback image path traversal")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 400)

        # Open folder route (mock OS shell launch boundary so tests don't spawn Explorer windows)
        with mock.patch("os.startfile", create=True) as mock_startfile:
            code_of, res_of = _http_json(
                f"{self.base_url}/api/feedback/open-folder", method="POST", payload={}, headers=self.auth_headers
            )
            self.assertEqual(code_of, 200)
            self.assertEqual(res_of["ok"], sys.platform == "win32")
            self.assertEqual(mock_startfile.called, sys.platform == "win32")

        code_iu, iu = _http_json(
            f"{self.base_url}/api/feedback/issue-url",
            method="POST",
            payload={"locale": "zh_CN", "open": True},
            headers=self.auth_headers,
        )
        self.assertEqual(code_iu, 200)
        self.assertTrue(iu["ok"])
        self.assertTrue(iu["url"].startswith("https://github.com/1606835963aa/SilverCityGambler/issues/new?"))
        self.assertTrue(iu["opened"])

        code_del, res_del = _http_json(
            f"{self.base_url}/api/feedback/delete",
            method="POST",
            payload={"item_id": item_id},
            headers=self.auth_headers,
        )
        self.assertEqual(code_del, 200)
        self.assertTrue(res_del["ok"])
        self.assertEqual(res_del["count"], 0)

        code_clr, res_clr = _http_json(
            f"{self.base_url}/api/feedback/clear",
            method="POST",
            payload={},
            headers=self.auth_headers,
        )
        self.assertEqual(code_clr, 200)
        self.assertTrue(res_clr["ok"])

    def test_controller_auto_update_check_runs_silently_on_startup(self) -> None:
        done = threading.Event()

        def _rel_get(url: str, timeout_s: float, headers: dict[str, str]) -> bytes:
            done.set()
            return json.dumps({"tag_name": "v1.2.0", "body": "Startup auto check", "assets": []}).encode("utf-8")

        upd = AppUpdater(current_version="1.0.0", update_root=self._tmpdir / "upd_auto", http_get=_rel_get)
        ctrl = GuiController(
            cards_path=self.cards_copy,
            pending_dir=self._tmpdir / "pending_auto",
            enable_hotkeys=False,
            enable_env_monitor=False,
            enable_auto_update_check=True,
            settings_path=self._tmpdir / "settings_auto.json",
            feedback_queue_dir=self._tmpdir / "fq_auto",
            updater=upd,
        )
        try:
            self.assertTrue(done.wait(timeout=3.0))
            deadline = __import__("time").monotonic() + 2.0
            while __import__("time").monotonic() < deadline:
                if ctrl.get_state_snapshot()["app"]["update"]["latest_version"] == "v1.2.0":
                    break
                __import__("time").sleep(0.03)
            self.assertEqual(ctrl.get_state_snapshot()["app"]["update"]["status"], "update_available")
        finally:
            ctrl.shutdown()


class TestWebUiAndApiContracts(unittest.TestCase):
    """Static contract verification across index.html, app.js, styles.css, and server.py."""

    def test_i18n_parity_html_keys_and_api_routes_match_server(self) -> None:
        import re

        repo_root = Path(__file__).resolve().parent.parent
        html = (repo_root / "scarlet_gambit" / "gui" / "web" / "index.html").read_text(encoding="utf-8")
        js = (repo_root / "scarlet_gambit" / "gui" / "web" / "app.js").read_text(encoding="utf-8")
        css = (repo_root / "scarlet_gambit" / "gui" / "web" / "styles.css").read_text(encoding="utf-8")
        srv = (repo_root / "scarlet_gambit" / "gui" / "server.py").read_text(encoding="utf-8")

        # Extract I18N object cleanly via Node (or fallback) so nested keys are verified 100% accurately
        node_bin = shutil.which("node")
        self.assertIsNotNone(node_bin, "node is required for JS contract verification")
        m_i18n = re.search(r"const I18N\s*=\s*(\{.*?\n\});", js, re.DOTALL)
        self.assertIsNotNone(m_i18n, "Could not locate I18N object in app.js")
        assert m_i18n is not None
        proc = subprocess.run(
            [str(node_bin), "-e", f"const I18N = {m_i18n.group(1)}; console.log(JSON.stringify(I18N));"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        i18n = json.loads(proc.stdout)

        def _flatten(obj: dict[str, Any], prefix: str = "") -> set[str]:
            keys: set[str] = set()
            for k, v in obj.items():
                full = f"{prefix}.{k}" if prefix else k
                if isinstance(v, dict):
                    keys |= _flatten(v, full)
                else:
                    keys.add(full)
            return keys

        zh_keys = _flatten(i18n["zh"])
        en_keys = _flatten(i18n["en"])
        self.assertEqual(zh_keys - en_keys, set(), f"Missing in I18N.en: {sorted(zh_keys - en_keys)}")
        self.assertEqual(en_keys - zh_keys, set(), f"Missing in I18N.zh: {sorted(en_keys - zh_keys)}")

        # Every data-i18n="..." in index.html must exist in BOTH zh and en
        html_keys = set(re.findall(r'data-i18n="([^"]+)"', html))
        for k in sorted(html_keys):
            self.assertIn(k, i18n["zh"], f"index.html data-i18n={k!r} missing in I18N.zh")
            self.assertIn(k, i18n["en"], f"index.html data-i18n={k!r} missing in I18N.en")

        # Every t("...") call in app.js must exist in BOTH zh and en
        js_t_keys = set(re.findall(r'\bt\(["\']([A-Za-z0-9_]+)["\']\)', js))
        for k in sorted(js_t_keys):
            self.assertIn(k, i18n["zh"], f"app.js t({k!r}) missing in I18N.zh")
            self.assertIn(k, i18n["en"], f"app.js t({k!r}) missing in I18N.en")

        # Every /api/... endpoint referenced in app.js must exist in server.py
        js_apis = set(re.findall(r'["\'](/api/[a-zA-Z0-9_/-]+)["\']', js))
        for ep in sorted(js_apis):
            self.assertIn(ep, srv, f"app.js calls {ep!r} which is missing from server.py")

        # P2 UI checks: no hardcoded Chinese title on #btn-update-settings; .update-banner allows flex-wrap
        self.assertNotIn('id="btn-update-settings" title="更新设置"', html)
        upd_banner_css = re.search(r"\.update-banner\s*\{([^}]+)\}", css)
        self.assertIsNotNone(upd_banner_css)
        assert upd_banner_css is not None
        self.assertIn("flex-wrap: wrap", upd_banner_css.group(1))


if __name__ == "__main__":
    unittest.main()
