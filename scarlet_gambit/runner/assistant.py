"""Modular, bilingual, headless-testable Scarlet Gambit automation assistant."""

from __future__ import annotations

import argparse
import ctypes
import random
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import cv2
import numpy as np

from scarlet_gambit.data_loader import (
    CardDatabase,
    LocalePack,
    UnknownQueueDeduper,
    load_all_locales,
    load_rules,
)
from scarlet_gambit.engine.deck_tracker import DeckTracker
from scarlet_gambit.engine.models import (
    OpponentConfig,
    OwnedInformant,
    PlayingCard,
    RoundState,
    ShopOffer,
    ShopState,
)
from scarlet_gambit.engine.play_planner import PlayPlanner
from scarlet_gambit.engine.scoring import ScoringEngine, default_hand_levels
from scarlet_gambit.engine.shop_planner import ShopPlanner
from scarlet_gambit.paths import app_root
from scarlet_gambit.vision.cards_vision import HandVisionReader, normalize_to_logical_1080p
from scarlet_gambit.vision.coordinates import (
    BTN_CHALLENGE,
    BTN_CONTINUE,
    BTN_DISCARD,
    BTN_FINALE_CONTINUE,
    BTN_FINALE_TALLY,
    BTN_FIRST_CLEAR_EXIT,
    BTN_INFORMANT_SELL_OFFSET,
    BTN_OPPONENT_PAGE_NEXT,
    BTN_PLAY,
    BTN_RETRY,
    BTN_SHOP_NEXT_ROUND,
    BTN_SHOP_REROLL,
    BTN_SKIP_REWARD,
    BTN_START_STAGE,
    HIGH_OPPONENT_DIFFICULTY_ROWS,
    INFORMANT_SLOT_CENTERS,
    RED_ROSE_DIFFICULTY_ROWS,
    SHOP_BUY_CLICK_REL,
    SHOP_PORTRAIT_REL,
    SHOP_SLOT_BOXES,
)
from scarlet_gambit.vision.ocr_worker import OcrResult, PersistentWinRTOcr
from scarlet_gambit.vision.shop_vision import (
    CardIconBank,
    HudDigitBank,
    compute_color_phash,
    parse_shop_offers,
    read_clue_balance_visual,
    read_player_score_visual,
    read_victory_clue_gain_visual,
)
from scarlet_gambit.vision.stage_vision import (
    format_stage_progress_bar,
    inspect_level_select_stages,
    pick_next_uncleared_stage,
)
from .input_driver import FailsafeTriggered, InputSink, Win32InputDriver
from .state_machine import (
    SessionClueLedger,
    classify_screen_state,
    compute_shop_snapshot,
    detect_locale_from_ocr,
    find_button_center,
    is_stage_locked,
    parse_hud_snapshot,
    parse_opponent_clear_progress,
    parse_victory_clue_gain,
)

REPO_ROOT = app_root()


@dataclass
class FrameObservation:
    frame_rgb: np.ndarray | None
    ocr_lines: list[dict[str, Any]]


class FrameSource(Protocol):
    def capture(self, lang: str) -> FrameObservation: ...
    def close(self) -> None: ...


@dataclass
class RunnerConfig:
    locale: str = "auto"  # "auto" | "zh_CN" | "en_US"
    opponent_id: str = "red_rose"
    difficulty: str = "II"
    auto_shop: bool = True
    auto_continue: bool = False
    auto_progress: bool = False  # Scan Level Select green checkmarks/locks & auto-clear I -> VIII sequentially
    max_stage_retries: int = 3
    enter_finale: bool = False  # False = click Tally (结算) at 12/12; True = enter Scarlet Finale
    post_play_timeout_s: float = 45.0  # Accommodates 20s+ late-round Informant chains
    poll_interval_s: float = 0.45
    mc_samples: int = 80
    mc_seed: int | None = None
    max_steps: int = 0  # 0 = unlimited
    pending_dir: Path = field(default_factory=lambda: REPO_ROOT / "pending_cards")
    save_unknown_cards: bool = True
    dry_run: bool = False


class ScarletGambitAssistant:
    """Orchestrates Vision -> StateMachine -> Engine -> Safe Input with full testability."""

    def __init__(
        self,
        config: RunnerConfig,
        frame_source: FrameSource,
        input_sink: InputSink,
        *,
        card_db: CardDatabase | None = None,
        rules: dict[str, Any] | None = None,
        locales: dict[str, LocalePack] | None = None,
        hand_reader: HandVisionReader | None = None,
        icon_bank: CardIconBank | None = None,
        logger: Callable[[str], None] | None = None,
        on_telemetry: Callable[[dict[str, Any]], None] | None = None,
        stop_event: threading.Event | None = None,
    ):
        self.cfg = config
        self.frame_source = frame_source
        self.input_sink = input_sink
        self.card_db = card_db or CardDatabase.load()
        self.rules = rules or load_rules()
        self.locales = locales or load_all_locales()
        self.locale_list = list(self.locales.values())
        self.hand_reader = hand_reader or HandVisionReader()
        self.icon_bank = icon_bank if icon_bank is not None else CardIconBank.load()
        self.digit_bank = HudDigitBank.load()
        self.log = logger or (lambda msg: print(msg, flush=True))
        self.on_telemetry = on_telemetry
        self.stop_event = stop_event
        self._last_telemetry: dict[str, Any] = {}

        self.scoring = ScoringEngine(self.card_db, self.rules)
        self.play_planner = PlayPlanner(self.scoring, mc_samples=config.mc_samples)
        self.shop_planner = ShopPlanner(self.scoring, self.card_db, self.rules)

        self.opponent = OpponentConfig.from_rules(self.rules, config.opponent_id)
        self.tracker = DeckTracker.for_opponent(self.opponent)
        self.hand_levels = default_hand_levels()
        self.informants: list[OwnedInformant] = []
        self.clue_ledger = SessionClueLedger(
            initial_clues=int(self.rules["economy"]["base_starting_clues"]) + self.opponent.starting_clues_bonus
        )
        self.deduper = UnknownQueueDeduper(config.pending_dir / "queue.jsonl")

        self.active_locale_key: str = "zh_CN" if config.locale == "auto" else config.locale
        self.current_round: int = 1
        self.total_rounds: int = int(self.rules["difficulties"].get(config.difficulty, {}).get("regular_rounds", 8))
        self._round_target_cache: int | None = None
        self._round_score_max: int = 0
        self._round_plays_left: int = self.opponent.plays_per_round
        self._round_discards_left: int = self._default_round_discards()
        self.reroll_cost: int = int(self.rules["economy"]["reroll_base_cost"])
        self.rerolls_used: int = 0
        self.lagers_used: int = 0
        self.seals_used: int = 0
        self.consecutive_high_card: int = 0
        self._in_shop: bool = False
        self._last_shop_snapshot: str = ""
        self._shop_no_change_retries: int = 0
        self._shop_visit_actions: int = 0
        self._shop_sell_attempts: int = 0
        self._last_sell_idx: int | None = None
        self._last_sell_owned_before: int | None = None
        self._in_active_run: bool = False
        self._saw_clear_victory: bool = False
        self._stage_failures: int = 0
        self._last_selected_stage: str = ""
        self._selected_stage_clicks: int = 0
        self._stage_progress: list[dict[str, str]] = []
        self._rng = random.Random(config.mc_seed) if config.mc_seed is not None else random.Random()

    def _default_round_discards(self) -> int:
        delta = int(self.rules["difficulties"].get(self.cfg.difficulty, {}).get("discard_delta", 0))
        return max(0, self.opponent.discards_per_round + delta)

    def _reset_round_trackers(self) -> None:
        self._round_target_cache = None
        self._round_score_max = 0
        self._round_plays_left = self.opponent.plays_per_round
        self._round_discards_left = self._default_round_discards()

    def reset_run_state(self) -> None:
        self.tracker = DeckTracker.for_opponent(self.opponent)
        self.hand_levels = default_hand_levels()
        self.informants = []
        self.clue_ledger = SessionClueLedger(
            initial_clues=int(self.rules["economy"]["base_starting_clues"]) + self.opponent.starting_clues_bonus
        )
        self.current_round = 1
        self._reset_round_trackers()
        self._saw_clear_victory = False
        self.reroll_cost = int(self.rules["economy"]["reroll_base_cost"])
        self.rerolls_used = 0
        self.lagers_used = 0
        self.seals_used = 0
        self.consecutive_high_card = 0
        self._in_shop = False
        self.deduper.reset_shop_session()

    def _emit_telemetry(self, **patch: Any) -> None:
        self._last_telemetry.update(patch)
        self._last_telemetry["difficulty"] = self.cfg.difficulty
        self._last_telemetry["round_num"] = self.current_round
        self._last_telemetry["total_rounds"] = self.total_rounds
        self._last_telemetry["locale"] = self.active_locale_key
        self._last_telemetry["clues"] = self.clue_ledger.current
        self._last_telemetry["stage_progress"] = list(self._stage_progress)
        self._last_telemetry["informants"] = [
            {
                "card_id": inf.card_id,
                "edition": inf.edition,
                "fated": inf.fated,
                "name_zh": self.card_db.get(inf.card_id).display_name("zh") if self.card_db.get(inf.card_id) else inf.card_id,
                "name_en": self.card_db.get(inf.card_id).display_name("en") if self.card_db.get(inf.card_id) else inf.card_id,
            }
            for inf in self.informants
        ]
        if self.on_telemetry is not None:
            try:
                self.on_telemetry(dict(self._last_telemetry))
            except Exception:
                pass

    def _active_locale(self) -> LocalePack:
        return self.locales.get(self.active_locale_key, self.locale_list[0])

    @staticmethod
    def _is_difficulty_selected(ocr_lines: list[dict[str, Any]], target_diff: str) -> bool:
        """Check whether the right-hand stage detail panel currently displays `target_diff` (exact Roman match)."""
        want = target_diff.lower()
        for ln in ocr_lines:
            raw = (ln.get("text") or "").strip().lower()
            compact = re.sub(r"\s+", "", raw)
            m = re.search(r"(?:难度|difficulty)([ivx1l|]+)", compact)
            if m:
                token = m.group(1).replace("1", "i").replace("l", "i").replace("|", "i")
                if token == want:
                    return True
        return False

    def _set_active_difficulty(self, difficulty: str) -> None:
        if difficulty != self.cfg.difficulty:
            self.cfg.difficulty = difficulty
            self._stage_failures = 0
        self.total_rounds = int(self.rules["difficulties"].get(difficulty, {}).get("regular_rounds", 8))
        self._round_discards_left = self._default_round_discards()

    def _ui_keywords(self, key: str) -> list[str]:
        kws: list[str] = []
        for loc in self.locale_list:
            kws.extend(loc.ui.get(key, []))
        return kws

    def _enqueue_unknown_offers(
        self,
        offers: list[ShopOffer],
        ocr_lines: list[dict[str, Any]],
        frame_rgb: np.ndarray | None,
    ) -> None:
        if not self.cfg.save_unknown_cards:
            return
        rgb1080 = normalize_to_logical_1080p(frame_rgb) if frame_rgb is not None else None
        for offer in offers:
            if offer.sold_out or offer.card_id is not None:
                continue
            sx0, sy0, sx1, sy1 = SHOP_SLOT_BOXES[offer.slot_index]
            phash = ""
            card_rel = ""
            if rgb1080 is not None:
                px0, py0, px1, py1 = SHOP_PORTRAIT_REL
                por = rgb1080[sy0 + py0 : sy0 + py1, sx0 + px0 : sx0 + px1]
                phash = compute_color_phash(por)

            slot_texts = []
            for ln in ocr_lines:
                txt = (ln.get("text") or "").strip()
                words = ln.get("words") or []
                if txt and words:
                    cx = (min(w["x"] for w in words) + max(w["x"] + w["w"] for w in words)) / 2.0
                    cy = (min(w["y"] for w in words) + max(w["y"] + w["h"] for w in words)) / 2.0
                    if sx0 - 10 <= cx <= sx1 + 10 and sy0 - 10 <= cy <= sy1 + 15:
                        slot_texts.append(txt)
            effect_ocr = " ".join(slot_texts)

            if self.deduper.is_duplicate(offer.raw_name, effect_ocr, phash, self.current_round, offer.slot_index):
                continue

            # Save ONLY the cropped card box (zero full-screen UID!)
            if rgb1080 is not None:
                shot_dir = self.cfg.pending_dir / "crops"
                shot_dir.mkdir(parents=True, exist_ok=True)
                fname = f"r{self.current_round}_s{offer.slot_index}_{phash[:8] or 'unk'}.png"
                crop = rgb1080[sy0:sy1, sx0:sx1]
                bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".png", bgr)
                if ok:
                    (shot_dir / fname).write_bytes(buf.tobytes())
                    card_rel = f"crops/{fname}"

            rec = self.deduper.enqueue(
                name_guess=offer.raw_name,
                category_hint=offer.category,
                price=offer.price,
                effect_ocr=effect_ocr,
                color_phash=phash,
                round_num=self.current_round,
                slot_index=offer.slot_index,
                card_image_rel=card_rel,
                locale=self.active_locale_key,
            )
            if rec:
                self.log(f"[unknown] queued {rec['id']} slot={offer.slot_index} cat={offer.category} name={offer.raw_name!r}")

    def _estimate_next_threshold(self, next_round: int) -> int:
        diff = self.rules["difficulties"].get(self.cfg.difficulty, {})
        th = diff.get("thresholds", [])
        if 1 <= next_round <= len(th):
            return int(th[next_round - 1])
        return int(th[-1] * 1.35) if th else 4500

    def _handle_shop(self, obs: FrameObservation, hud: Any) -> str:
        if not self._in_shop:
            self._in_shop = True
            self.reroll_cost = int(self.rules["economy"]["reroll_base_cost"])
            self.rerolls_used = 0
            self._last_shop_snapshot = ""
            self._shop_no_change_retries = 0
            self._shop_visit_actions = 0
            self._shop_sell_attempts = 0
            self._last_sell_idx = None
            self._last_sell_owned_before = None
            self.deduper.reset_shop_session()

        # Verify previous sell action against live HUD informant count
        if self._last_sell_idx is not None and hud.informants_owned is not None:
            if self._last_sell_owned_before is not None and hud.informants_owned < self._last_sell_owned_before:
                if 0 <= self._last_sell_idx < len(self.informants):
                    sold = self.informants.pop(self._last_sell_idx)
                    self.clue_ledger.on_gain(sold.sell_value)
            elif 0 <= self._last_sell_idx < len(self.informants):
                # Sell did not reduce count (e.g. Fated / unsellable card!) — mark fated to prevent retry loops
                self.informants[self._last_sell_idx].fated = True
            self._last_sell_idx = None
            self._last_sell_owned_before = None

        vis_clues = read_clue_balance_visual(obs.frame_rgb, self.digit_bank)
        clues = self.clue_ledger.observe_ocr(vis_clues if vis_clues is not None else hud.clues)
        offers = parse_shop_offers(
            obs.ocr_lines,
            self.card_db,
            self.locale_list,
            frame_rgb=obs.frame_rgb,
            icon_bank=self.icon_bank,
        )
        self._enqueue_unknown_offers(offers, obs.ocr_lines, obs.frame_rgb)

        snap = compute_shop_snapshot(offers, clues, hud.informants_owned)
        if snap == self._last_shop_snapshot:
            self._shop_no_change_retries += 1
        else:
            self._last_shop_snapshot = snap
            self._shop_no_change_retries = 0
        self._shop_visit_actions += 1

        # Hard anti-loop guard: exit shop if unreadable clues, 2 unchanged frames, or >14 actions in one shop visit
        if (
            (not self.cfg.auto_shop)
            or clues is None
            or self._shop_no_change_retries >= 2
            or self._shop_visit_actions > 14
        ):
            if clues is None:
                self.log("[shop] clue balance unreadable; exiting shop safely instead of reusing stale clues")
            elif self._shop_visit_actions > 14:
                self.log("[shop] reached per-visit action cap; advancing to next round safely")
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("next_round"), y_min=860) or BTN_SHOP_NEXT_ROUND
            self.input_sink.click(btn[0], btn[1], reason="shop_next_round")
            self._in_shop = False
            self.clue_ledger.on_leave_shop()
            return "shop_next_round"

        next_target = self._estimate_next_threshold(self.current_round + 1)
        fated_chance = float(self.rules["difficulties"].get(self.cfg.difficulty, {}).get("fated_chance", 0.0))
        # Live runner currently activates Informants & Lagers directly; exclude unactivated Wax Seals
        # (e.g. Data Leak sits in right seal slot until manually clicked) so clues go into Informants/Lagers.
        planner_offers = [
            ShopOffer(
                slot_index=o.slot_index,
                card_id=o.card_id,
                category=o.category,
                price=o.price,
                edition=o.edition,
                fated=o.fated,
                sold_out=True if o.category == "seal" else o.sold_out,
                raw_name=o.raw_name,
            )
            for o in offers
        ]
        sstate = ShopState(
            offers=planner_offers,
            clues=clues,
            informants=self.informants,
            hand_levels=self.hand_levels,
            round_completed=self.current_round,
            total_rounds=self.total_rounds,
            next_round_target=next_target,
            reroll_cost=self.reroll_cost,
            rerolls_used=self.rerolls_used,
            opponent=self.opponent,
            difficulty=self.cfg.difficulty,
            deck_cards=self.tracker.full_deck,
            lagers_used=self.lagers_used,
            seals_used=self.seals_used,
            fated_chance=fated_chance,
        )
        dec = self.shop_planner.choose_action(sstate)
        self.log(f"[shop] clues={clues} decision={dec.action} ({dec.reason})")
        self._emit_telemetry(
            screen_state="shop",
            shop_offers=[
                {
                    "slot_index": o.slot_index,
                    "card_id": o.card_id,
                    "category": o.category,
                    "price": o.price,
                    "sold_out": o.sold_out,
                    "edition": o.edition,
                    "fated": o.fated,
                    "raw_name": o.raw_name,
                    "name_zh": self.card_db.get(o.card_id).display_name("zh") if o.card_id and self.card_db.get(o.card_id) else o.raw_name,
                    "name_en": self.card_db.get(o.card_id).display_name("en") if o.card_id and self.card_db.get(o.card_id) else o.raw_name,
                }
                for o in offers
            ],
            last_decision={
                "action": f"shop_{dec.action}",
                "reason": dec.reason,
                "hand_type": None,
                "expected_score": None,
            },
        )

        if dec.action == "reorder" and dec.new_order:
            # Perform one vertical drag per step to move an out-of-place Informant to its target slot
            cur = list(range(len(self.informants)))
            target = list(dec.new_order)
            for dst_idx, src_orig in enumerate(target):
                cur_pos = cur.index(src_orig)
                if cur_pos != dst_idx and cur_pos < len(INFORMANT_SLOT_CENTERS) and dst_idx < len(INFORMANT_SLOT_CENTERS):
                    p0 = INFORMANT_SLOT_CENTERS[cur_pos]
                    p1 = INFORMANT_SLOT_CENTERS[dst_idx]
                    self.input_sink.drag(p0[0], p0[1], p1[0], p1[1], reason=f"reorder_informant_{cur_pos}_to_{dst_idx}")
                    item = self.informants.pop(cur_pos)
                    self.informants.insert(dst_idx, item)
                    return "shop_reorder"
            return "shop_reorder"

        if dec.action == "sell" and 0 <= dec.informant_index < len(self.informants):
            idx = dec.informant_index
            if idx < len(INFORMANT_SLOT_CENTERS) and self._shop_sell_attempts < 3:
                self._shop_sell_attempts += 1
                sx, sy = INFORMANT_SLOT_CENTERS[idx]
                self.input_sink.click(sx, sy, reason=f"select_informant_{idx}_for_sell")
                # Wait for 'N | 出售' pill popup to animate open to the right of the selected slot
                self.input_sink.sleep(0.32)
                sell_x = sx + BTN_INFORMANT_SELL_OFFSET[0]
                sell_y = sy + BTN_INFORMANT_SELL_OFFSET[1]
                self.input_sink.click(sell_x, sell_y, reason=f"sell_informant_{idx}")
                self.input_sink.sleep(0.35)
                if hud.informants_owned is not None:
                    # Defer pop until next frame verifies HUD informant count actually decreased
                    self._last_sell_idx = idx
                    self._last_sell_owned_before = hud.informants_owned
                else:
                    sold = self.informants.pop(idx)
                    self.clue_ledger.on_gain(sold.sell_value)
                return "shop_sell"
            # Sell attempt budget exhausted -> advance safely instead of looping
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("next_round"), y_min=860) or BTN_SHOP_NEXT_ROUND
            self.input_sink.click(btn[0], btn[1], reason="shop_next_round")
            self._in_shop = False
            self.clue_ledger.on_leave_shop()
            return "shop_next_round"

        if dec.action == "buy" and 0 <= dec.slot_index < len(offers):
            off = offers[dec.slot_index]
            sx0, sy0, _, _ = SHOP_SLOT_BOXES[dec.slot_index]
            cx = sx0 + SHOP_BUY_CLICK_REL[0]
            cy = sy0 + SHOP_BUY_CLICK_REL[1]
            self.input_sink.click(cx, cy, reason=f"buy_slot_{dec.slot_index}_{off.card_id}")
            self.clue_ledger.on_spend(off.price)
            if off.category == "lager" and off.card_id:
                cdef = self.card_db.get(off.card_id)
                if cdef and cdef.upgrade_hand_type:
                    ht = cdef.upgrade_hand_type
                    self.hand_levels[ht] = self.hand_levels.get(ht, 1) + 1
                    self.lagers_used += 1
            elif off.category == "informant" and off.card_id and len(self.informants) < self.opponent.informant_slots:
                self.informants.append(
                    OwnedInformant(
                        card_id=off.card_id,
                        edition=off.edition,
                        fated=off.fated,
                        buy_price=off.price,
                    )
                )
            elif off.category == "seal" and off.card_id == "seal_data_leak":
                self.clue_ledger.on_gain(min(20, max(0, clues - off.price)))
                self.seals_used += 1
            return "shop_buy"

        if dec.action == "reroll":
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("reroll"), y_min=860) or BTN_SHOP_REROLL
            self.input_sink.click(btn[0], btn[1], reason="shop_reroll")
            self.clue_ledger.on_spend(self.reroll_cost)
            self.reroll_cost += int(self.rules["economy"]["reroll_increment"])
            self.rerolls_used += 1
            return "shop_reroll"

        btn = find_button_center(obs.ocr_lines, self._ui_keywords("next_round"), y_min=860) or BTN_SHOP_NEXT_ROUND
        self.input_sink.click(btn[0], btn[1], reason="shop_next_round")
        self._in_shop = False
        self.clue_ledger.on_leave_shop()
        return "shop_next_round"

    def _handle_in_game(self, obs: FrameObservation, hud: Any) -> str:
        if self._in_shop:
            self._in_shop = False
            self.clue_ledger.on_leave_shop()
        if hud.round_num and hud.round_num != self.current_round:
            self.current_round = hud.round_num
            self._reset_round_trackers()
            self.tracker.start_round()
        if hud.total_rounds:
            self.total_rounds = hud.total_rounds
        if hud.score_target is not None and hud.score_target >= 100:
            # Lock the highest valid target read in this round (immune to single-frame OCR truncation)
            if self._round_target_cache is None or hud.score_target > self._round_target_cache:
                self._round_target_cache = hud.score_target
        vis_clues = read_clue_balance_visual(obs.frame_rgb, self.digit_bank)
        if vis_clues is not None:
            self.clue_ledger.observe_ocr(vis_clues)
        vis_score_cur = read_player_score_visual(obs.frame_rgb, self.digit_bank) if hud.score_current is None else None
        score_cur_eff = hud.score_current if hud.score_current is not None else vis_score_cur
        if score_cur_eff is not None and score_cur_eff > self._round_score_max:
            self._round_score_max = score_cur_eff
        cur = max(self._round_score_max, score_cur_eff or 0)
        if hud.plays_left is not None:
            self._round_plays_left = hud.plays_left
        if hud.discards_left is not None:
            self._round_discards_left = hud.discards_left
        plays_left = self._round_plays_left
        discards_left = self._round_discards_left
        target_eff = self._round_target_cache if self._round_target_cache is not None else hud.score_target
        self._emit_telemetry(
            screen_state="in_game",
            score_current=cur if (score_cur_eff is not None or self._round_score_max > 0) else self._last_telemetry.get("score_current"),
            score_target=target_eff if target_eff is not None else self._last_telemetry.get("score_target"),
            plays_left=plays_left,
            discards_left=discards_left,
        )

        if obs.frame_rgb is None:
            return "waiting_frame"
        vis_cards, meta = self.hand_reader.read_hand(obs.frame_rgb)
        if not vis_cards or meta.get("layout") != "clean":
            return "waiting_clean_hand"

        playing_cards = [PlayingCard(rank=c.rank, suit=c.suit, uid=c.slot) for c in vis_cards]
        self.tracker.mark_observed_hand(playing_cards)

        target = target_eff if (target_eff is not None and target_eff >= 100) else self._estimate_next_threshold(self.current_round)
        if score_cur_eff is not None and score_cur_eff >= target and target >= 100:
            # Already beat target score; wait cleanly for victory banner instead of burning an extra play!
            return "waiting_victory"

        rstate = RoundState(
            hand=playing_cards,
            deck_remaining=list(self.tracker.remaining),
            hand_levels=self.hand_levels,
            informants=self.informants,
            score_current=cur,
            score_target=target,
            plays_left=plays_left,
            discards_left=discards_left,
            round_num=self.current_round,
            total_rounds=self.total_rounds,
            clues=self.clue_ledger.current or 0,
            opponent=self.opponent,
            difficulty=self.cfg.difficulty,
            consecutive_high_card=self.consecutive_high_card,
            lagers_used=self.lagers_used,
            seals_used=self.seals_used,
            deck_chaos_count=self.tracker.chaos_count,
        )
        decision = self.play_planner.choose_action(rstate, rng=self._rng)
        self.log(
            f"[play R{self.current_round}] {decision.action} idx={list(decision.indices)} "
            f"cards={[f'{vis_cards[i].rank}:{vis_cards[i].suit[0]}' for i in decision.indices]} "
            f"({decision.reason})"
        )
        selected_set = set(decision.indices)
        self._emit_telemetry(
            screen_state="in_game",
            score_current=cur,
            score_target=target,
            plays_left=plays_left,
            discards_left=discards_left,
            hand=[
                {
                    "slot": c.slot,
                    "rank": c.rank,
                    "suit": c.suit,
                    "selected": i in selected_set,
                }
                for i, c in enumerate(vis_cards)
            ],
            last_decision={
                "action": decision.action,
                "reason": decision.reason,
                "hand_type": decision.hand_type,
                "expected_score": round(float(decision.expected_score), 1) if decision.expected_score is not None else None,
            },
        )

        # Click each selected card
        for idx in decision.indices:
            card = vis_cards[idx]
            self.input_sink.click(card.center_x, card.center_y, reason=f"select_card_{idx}_{card.rank}_{card.suit}")

        if decision.action == "discard":
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("discard"), y_min=600, y_max=760) or BTN_DISCARD
            self.input_sink.click(btn[0], btn[1], reason="confirm_discard")
            self._round_discards_left = max(0, self._round_discards_left - 1)
            return "in_game_discard"

        btn = find_button_center(obs.ocr_lines, self._ui_keywords("play"), y_min=600, y_max=760) or BTN_PLAY
        self.input_sink.click(btn[0], btn[1], reason="confirm_play")
        self._round_plays_left = max(0, self._round_plays_left - 1)
        self.consecutive_high_card = (self.consecutive_high_card + 1) if decision.hand_type == "high_card" else 0
        return "in_game_play"

    def step_once(self) -> str:
        """Execute a single perceive -> decide -> act cycle. Ideal entry point for Seam 2 tests."""
        self.input_sink.check_failsafe()
        if not self.input_sink.is_game_focused():
            self.log("[focus] game window is not focused; pausing gracefully (not stealing focus)")
            self._emit_telemetry(screen_state="paused_unfocused")
            self.input_sink.sleep(self.cfg.poll_interval_s)
            return "paused_unfocused"

        ocr_lang = self._active_locale().ocr_language
        obs = self.frame_source.capture(ocr_lang)

        if self.cfg.locale == "auto" and obs.ocr_lines:
            self.active_locale_key = detect_locale_from_ocr(obs.ocr_lines, self.locales, current=self.active_locale_key)

        has_hand = False
        if obs.frame_rgb is not None:
            has_hand = self.hand_reader.detect_hand_geometry(obs.frame_rgb) is not None

        state = classify_screen_state(obs.ocr_lines, self.locale_list, has_hand_cards=has_hand)
        hud = parse_hud_snapshot(obs.ocr_lines, screen_state=state)
        if hud.round_num:
            if hud.round_num != self.current_round:
                self._reset_round_trackers()
            self.current_round = hud.round_num
        if hud.total_rounds:
            self.total_rounds = hud.total_rounds
        if state in ("in_game", "round_banner") and hud.score_target is not None and hud.score_target >= 100:
            if self._round_target_cache is None or hud.score_target > self._round_target_cache:
                self._round_target_cache = hud.score_target
        self._emit_telemetry(
            screen_state=state,
            score_current=hud.score_current if hud.score_current is not None else self._last_telemetry.get("score_current"),
            score_target=self._round_target_cache if self._round_target_cache is not None else (
                hud.score_target if hud.score_target is not None else self._last_telemetry.get("score_target")
            ),
            plays_left=hud.plays_left if hud.plays_left is not None else self._last_telemetry.get("plays_left"),
            discards_left=hud.discards_left if hud.discards_left is not None else self._last_telemetry.get("discards_left"),
        )

        if state == "finale_choice":
            self._saw_clear_victory = True
            gain = parse_victory_clue_gain(obs.ocr_lines)
            if gain is None:
                gain = read_victory_clue_gain_visual(obs.frame_rgb, self.digit_bank)
            self.clue_ledger.on_victory_gain(gain)
            if self.cfg.enter_finale:
                btn = find_button_center(obs.ocr_lines, self._ui_keywords("scarlet_finale"), y_min=860) or BTN_FINALE_CONTINUE
                self.input_sink.click(btn[0], btn[1], reason="finale_choice_continue")
                return "finale_continue"
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("tally"), y_min=860) or BTN_FINALE_TALLY
            self.input_sink.click(btn[0], btn[1], reason="finale_choice_tally")
            return "finale_tally"

        if state == "victory":
            if self.current_round >= self.total_rounds:
                self._saw_clear_victory = True
            self._round_score_max = 0
            gain = parse_victory_clue_gain(obs.ocr_lines)
            if gain is None:
                gain = read_victory_clue_gain_visual(obs.frame_rgb, self.digit_bank)
            self.clue_ledger.on_victory_gain(gain)
            self.input_sink.click(BTN_CONTINUE[0], BTN_CONTINUE[1], reason="victory_continue")
            return "victory_continue"

        if state == "round_banner":
            self._round_score_max = 0
            self.input_sink.click(BTN_CONTINUE[0], BTN_CONTINUE[1], reason="banner_continue")
            return "banner_continue"

        if state == "modal_confirm":
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("confirm"), y_min=850) or (960, 1010)
            self.input_sink.click(btn[0], btn[1], reason="modal_confirm")
            return "modal_confirm"

        if state == "shop":
            self._round_score_max = 0
            return self._handle_shop(obs, hud)

        if state == "in_game":
            self._in_active_run = True
            return self._handle_in_game(obs, hud)

        if state == "clear_summary":
            if self._in_active_run:
                summary_txt = " ".join((ln.get("text") or "") for ln in obs.ocr_lines)
                explicit_win = any(k in summary_txt for k in ("完美通关", "窥秘成功", "竞秘成功", "Perfect Clear", "Victory"))
                explicit_loss = any(k in summary_txt for k in ("失败", "Defeat", "Failed"))
                if (self._saw_clear_victory or explicit_win) and not explicit_loss:
                    self._stage_failures = 0
                else:
                    self._stage_failures += 1
                self._in_active_run = False
            self.input_sink.click(BTN_CONTINUE[0], BTN_CONTINUE[1], reason="clear_summary_continue")
            return "clear_summary_continue"

        if state == "clear_rewards":
            # Safety rule: NEVER auto-click Claim Rewards (spends Free Time)
            btn = find_button_center(obs.ocr_lines, ["跳过", "Skip", "退出", "Exit"], y_min=880) or BTN_SKIP_REWARD
            self.input_sink.click(btn[0], btn[1], reason="clear_rewards_skip")
            return "clear_rewards_skip"

        if state == "clear_first_reward":
            self._saw_clear_victory = True
            self._stage_failures = 0
            self._in_active_run = False
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("exit"), y_min=880) or BTN_FIRST_CLEAR_EXIT
            self.input_sink.click(btn[0], btn[1], reason="first_clear_exit")
            return "first_clear_exit"

        if state == "failure":
            if self._in_active_run:
                self._stage_failures += 1
                self._in_active_run = False
            if self.cfg.auto_progress and self._stage_failures >= self.cfg.max_stage_retries:
                self.log(f"[progress] 难度 {self.cfg.difficulty} 连续失败已达上限 ({self.cfg.max_stage_retries})，安全停止")
                return "stopped_failure"
            if self.cfg.auto_continue or self.cfg.auto_progress:
                btn = find_button_center(obs.ocr_lines, self._ui_keywords("retry"), y_min=860) or BTN_RETRY
                self.input_sink.click(btn[0], btn[1], reason="failure_retry")
                self.reset_run_state()
                self._in_active_run = True
                return "failure_retry"
            return "stopped_failure"

        if state == "level_select":
            if not self.cfg.auto_continue and not self.cfg.auto_progress:
                return "idle_level_select"

            if self.cfg.auto_progress:
                if self._stage_failures >= self.cfg.max_stage_retries:
                    self.log(f"[progress] 难度 {self.cfg.difficulty} 连续失败已达上限 ({self.cfg.max_stage_retries})，安全停止")
                    return "stopped_failure"
                if obs.frame_rgb is not None:
                    stages = inspect_level_select_stages(obs.frame_rgb, opponent_id=self.opponent.id)
                    self._stage_progress = [{"difficulty": s.difficulty, "status": s.status} for s in stages]
                    self._emit_telemetry(screen_state="level_select")
                    self.log(f"[progress] 关卡状态: {format_stage_progress_bar(stages)}")
                    if stages and all(s.status == "cleared" for s in stages):
                        self.log(f"[progress] 全部 {len(stages)} 个难度已通关，自动停止！")
                        self._emit_telemetry(screen_state="all_stages_cleared", last_outcome="all_stages_cleared")
                        return "all_stages_cleared"
                    nxt = pick_next_uncleared_stage(stages)
                    if nxt is None:
                        self.log("[progress] 未检测到可挑战的未通关关卡（均处于锁定状态）")
                        return "stage_locked"
                    self._set_active_difficulty(nxt.difficulty)
                    if not (nxt.selected or self._is_difficulty_selected(obs.ocr_lines, nxt.difficulty)):
                        if self._last_selected_stage != nxt.difficulty:
                            self._last_selected_stage = nxt.difficulty
                            self._selected_stage_clicks = 0
                        if self._selected_stage_clicks < 2:
                            self._selected_stage_clicks += 1
                            self.input_sink.click(nxt.center[0], nxt.center[1], reason=f"select_difficulty_{nxt.difficulty}")
                            self.input_sink.sleep(0.45)
                            return "select_stage"
                    self._selected_stage_clicks = 0
                if is_stage_locked(obs.ocr_lines, self.locale_list):
                    self.log(f"[nav] difficulty {self.cfg.difficulty} is locked")
                    return "stage_locked"
                btn = find_button_center(obs.ocr_lines, self._ui_keywords("start_game"), y_min=880) or BTN_START_STAGE
                self.input_sink.click(btn[0], btn[1], reason=f"start_stage_{self.cfg.difficulty}")
                self.reset_run_state()
                self._in_active_run = True
                return "level_start"

            if is_stage_locked(obs.ocr_lines, self.locale_list):
                self.log(f"[nav] difficulty {self.cfg.difficulty} is locked")
                return "stage_locked"
            # Only click left difficulty row if the right detail pane isn't already showing target difficulty
            if not self._is_difficulty_selected(obs.ocr_lines, self.cfg.difficulty):
                row_map = RED_ROSE_DIFFICULTY_ROWS if self.opponent.id == "red_rose" else HIGH_OPPONENT_DIFFICULTY_ROWS
                if self.cfg.difficulty in row_map:
                    rx, ry = row_map[self.cfg.difficulty]
                    self.input_sink.click(rx, ry, reason=f"select_difficulty_{self.cfg.difficulty}")
                    self.input_sink.sleep(0.4)
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("start_game"), y_min=880) or BTN_START_STAGE
            self.input_sink.click(btn[0], btn[1], reason="start_stage")
            self.reset_run_state()
            self._in_active_run = True
            return "level_start"

        if state == "opponent_select":
            if not self.cfg.auto_continue and not self.cfg.auto_progress:
                return "idle_opponent_select"
            if self.cfg.auto_progress:
                prog = parse_opponent_clear_progress(obs.ocr_lines)
                if prog is not None and prog[0] >= prog[1]:
                    self.log(f"[progress] 全部难度已通关 ({prog[0]}/{prog[1]})，自动停止！")
                    self._emit_telemetry(screen_state="all_stages_cleared", last_outcome="all_stages_cleared")
                    return "all_stages_cleared"
            # Support paginating to Opponents 05 (Argos) / 06 (Gratia)
            if self.opponent.index >= 5:
                self.input_sink.click(BTN_OPPONENT_PAGE_NEXT[0], BTN_OPPONENT_PAGE_NEXT[1], reason="opponent_page_next")
                self.input_sink.sleep(0.35)
            btn = find_button_center(obs.ocr_lines, self._ui_keywords("challenge"), y_min=850) or BTN_CHALLENGE
            self.input_sink.click(btn[0], btn[1], reason="opponent_challenge")
            return "opponent_challenge"

        self.input_sink.sleep(self.cfg.poll_interval_s)
        return "unknown"

    def _interruptible_sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.stop_event is not None and self.stop_event.is_set():
                return
            self.input_sink.sleep(min(0.15, max(0.01, end - time.monotonic())))

    def run(self) -> int:
        steps = 0
        try:
            while self.cfg.max_steps <= 0 or steps < self.cfg.max_steps:
                if self.stop_event is not None and self.stop_event.is_set():
                    break
                outcome = self.step_once()
                self._emit_telemetry(last_outcome=outcome)
                steps += 1
                if outcome in ("stopped_failure", "stage_locked", "all_stages_cleared"):
                    break
                if outcome == "in_game_play":
                    # Wait generously for late-round multi-Informant scoring animations (up to post_play_timeout_s)
                    self._interruptible_sleep(min(2.2, self.cfg.post_play_timeout_s))
                else:
                    self._interruptible_sleep(self.cfg.poll_interval_s)
            return 0
        except FailsafeTriggered as exc:
            self.log(f"[FAILSAFE] Stopped safely: {exc}")
            self._emit_telemetry(screen_state="failsafe", last_outcome="failsafe")
            return 0
        finally:
            self.frame_source.close()


class LiveWindowFrameSource:
    """Captures the live game client area and OCRs it via PersistentWinRTOcr."""

    def __init__(self, hwnd: int, default_lang: str = "zh-Hans-CN"):
        self.hwnd = hwnd
        self.ocr = PersistentWinRTOcr(default_lang=default_lang)

    def capture(self, lang: str) -> FrameObservation:
        import win32gui
        from PIL import ImageGrab

        cl, ct, cr, cb = win32gui.GetClientRect(self.hwnd)
        left, top = win32gui.ClientToScreen(self.hwnd, (cl, ct))
        bbox = (left, top, left + (cr - cl), top + (cb - ct))
        img = ImageGrab.grab(bbox=bbox)
        rgb = np.array(img, dtype=np.uint8)
        rgb1080 = normalize_to_logical_1080p(rgb)
        res: OcrResult = self.ocr.recognize_rgb(rgb1080, lang=lang)
        return FrameObservation(frame_rgb=rgb1080, ocr_lines=res.lines)

    def close(self) -> None:
        self.ocr.close()


def _enable_dpi_awareness() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _find_game_window() -> int:
    import win32gui

    found: list[tuple[int, int, str]] = []

    def _cb(hwnd: int, _: Any) -> bool:
        if not win32gui.IsWindowVisible(hwnd):
            return True
        if win32gui.GetClassName(hwnd) != "UnrealWindow":
            return True
        title = win32gui.GetWindowText(hwnd)
        l, t, r, b = win32gui.GetWindowRect(hwnd)
        area = max(0, (r - l) * (b - t))
        pri = 0 if "silverpalace" in title.lower() else 1
        found.append((pri, -area, title, hwnd))  # type: ignore[arg-type]
        return True

    win32gui.EnumWindows(_cb, None)
    if not found:
        raise RuntimeError("No visible Silver Palace (UnrealWindow) game window found.")
    found.sort()
    return int(found[0][3])  # type: ignore[index]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scarlet Gambit bilingual automation assistant.")
    parser.add_argument("--locale", choices=["auto", "zh_CN", "en_US"], default="auto")
    parser.add_argument("--opponent", default="red_rose", choices=["red_rose", "alf", "lorin", "bentham", "argos", "gratia"])
    parser.add_argument("--difficulty", default="II", choices=["I", "II", "III", "IV", "V", "VI", "VII", "VIII"])
    parser.add_argument("--auto-shop", action="store_true", default=True)
    parser.add_argument("--no-auto-shop", dest="auto_shop", action="store_false")
    parser.add_argument("--auto-continue", action="store_true", default=False)
    parser.add_argument("--auto-progress", action="store_true", default=False, help="Auto-scan Level Select green checkmarks/locks and clear all stages sequentially (I -> VIII).")
    parser.add_argument("--max-stage-retries", type=int, default=3)
    parser.add_argument("--enter-finale", action="store_true", default=False)
    parser.add_argument("--play-timeout", type=float, default=45.0)
    parser.add_argument("--mc-samples", type=int, default=80)
    parser.add_argument("--dry-run", action="store_true", default=False)
    args = parser.parse_args(argv)

    _enable_dpi_awareness()
    hwnd = _find_game_window()
    cfg = RunnerConfig(
        locale=args.locale,
        opponent_id=args.opponent,
        difficulty=args.difficulty,
        auto_shop=args.auto_shop,
        auto_continue=args.auto_continue,
        auto_progress=args.auto_progress,
        max_stage_retries=args.max_stage_retries,
        enter_finale=args.enter_finale,
        post_play_timeout_s=args.play_timeout,
        mc_samples=args.mc_samples,
        dry_run=args.dry_run,
    )
    source = LiveWindowFrameSource(hwnd)
    driver = Win32InputDriver(hwnd, dry_run=args.dry_run)
    assistant = ScarletGambitAssistant(cfg, source, driver)
    print("Scarlet Gambit Assistant started. Move mouse to top-left corner or press F12/Pause for emergency stop.")
    return assistant.run()


if __name__ == "__main__":
    sys.exit(main())
