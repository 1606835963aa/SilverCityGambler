"""Single-session Coffee Workshop automation with a separate, explicit stage start."""

from __future__ import annotations

import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Callable

from scarlet_gambit.runner.input_driver import (
    FailsafeTriggered, FakeInputSink, FocusLost, UnsupportedViewport, Win32InputDriver,
)
from scarlet_gambit.vision.coffee import (
    PANELS, CoffeeFrame, read_coffee_frame, valid_order,
)
from scarlet_gambit.vision.coffee_menu import (
    LEVELS, PEAK, CoffeeLevel, level_center, menu_action, read_peak_quantity, read_peak_summary,
    read_settlement,
)


@dataclass(frozen=True)
class CoffeeSession:
    level: CoffeeLevel
    claim: bool = False
    rounds: int = 1

    def __post_init__(self):
        if (self.level not in LEVELS or type(self.claim) is not bool
                or type(self.rounds) is not int or not 1 <= self.rounds <= 150
                or (self.rounds > 1 and not self.claim)):
            raise ValueError("Invalid coffee session")


@dataclass(frozen=True)
class CoffeeAction:
    kind: str = "wait"
    item: str = ""
    retry: int = 0


_WAIT = CoffeeAction()


class CoffeePlan:
    """Advance only on a visible acknowledgement from the current ticket."""

    def __init__(self):
        self.order: tuple[str, ...] = ()
        self.served_directly = False
        self._expected = "beans"
        self._previous = CoffeeFrame()
        self._pending = ""
        self._before_click: CoffeeFrame | None = None
        self._clicked_at = 0.0
        self._retries = 0
        self._held = ""
        self._pressed_at = 0.0
        self._heat_line = 0

    def _release(self) -> CoffeeAction:
        item, self._held = self._held, ""
        if item == "heat":
            self._expected = "served"
        return CoffeeAction("release", item)

    def _click(self, item: str, frame: CoffeeFrame, now: float) -> CoffeeAction:
        self._pending = item
        self._before_click = frame
        self._clicked_at = now
        self._retries = 0
        return CoffeeAction("click", item)

    def next(self, frame: CoffeeFrame, now: float) -> CoffeeAction:
        previous, self._previous = self._previous, frame
        stage = frame.stage
        if self._held:
            if (stage != self._held or frame.position is None or frame.target is None
                    or now - self._pressed_at >= 1.85):
                return self._release()
            # Allow for the next capture and mouse-up latency near the target.
            line = self._heat_line + 12 if stage == "heat" else frame.target + 4
            return self._release() if frame.position <= line else _WAIT
        if stage == "complete":
            return CoffeeAction("stop", "complete")
        if stage in PANELS:
            if frame != previous or not valid_order(frame.order):
                return _WAIT
            # Compare the entire confirmed pre-click view, including the active
            # page, ticket, markers and Next button. Never retry a changed form.
            if frame == self._before_click:
                if self._retries >= 2 or now - self._clicked_at < 0.85:
                    return _WAIT
                self._clicked_at = now
                self._retries += 1
                return CoffeeAction("click", self._pending, retry=self._retries)
            # Some stages serve directly from the extras page, without a heat gauge.
            if (self._expected == "heat" and stage == "beans" and not frame.selected
                    and not frame.ready and self._pending == "next" and self._before_click
                    and self._before_click.stage == "extras" and now - self._clicked_at >= 0.5):
                self.served_directly = True
                self._expected = "served"
            if self._expected == "served" and stage == "beans":
                self._expected, self.order = "beans", ()
            if stage != self._expected or (self.order and frame.order != self.order):
                return _WAIT
            required = tuple(name for name in frame.order if name in PANELS[stage])
            if not frame.selected.issubset(required):
                return _WAIT
            self.order = frame.order
            if self._pending not in ("", "next") and self._pending not in frame.selected:
                return _WAIT
            self._pending, self._before_click = "", None
            missing = next((k for k in required if k not in frame.selected), "")
            if missing:
                return self._click(missing, frame, now)
            if not frame.ready:
                return _WAIT
            self._expected = "extras" if stage == "beans" else "heat"
            return self._click("next", frame, now)
        if (previous.stage != stage or frame.target is None or frame.position is None
                or not self.order or (frame.order and frame.order != self.order)):
            return _WAIT
        if stage == "heat" and self._expected == "heat":
            if frame.position < 782 or frame.target != previous.target:
                return _WAIT
            self._pending, self._before_click = "", None
            self._heat_line = frame.target
        elif stage == "froth" and "cream" in self.order:
            # Peak Hours can go directly from a confirmed cream topping to frothing.
            if (self._expected == "heat" and self._pending == "next" and self._before_click
                    and self._before_click.stage == "extras" and "cream" in self._before_click.selected):
                self._expected = "served"
                self._pending, self._before_click = "", None
            if self._expected != "served":
                return _WAIT
            # Gravity moves the pointer down. A small dead band avoids rapid toggles.
            if frame.position < frame.target + 14:
                return _WAIT
        else:
            return _WAIT
        self._held, self._pressed_at = stage, now
        return CoffeeAction("hold", stage)


class CoffeeAssistant:
    """Execute the same planner with real or recorded input. Dry runs emit only status."""

    def __init__(self, source, driver: Win32InputDriver | FakeInputSink, *,
                 dry_run: bool = True, stop_event: threading.Event | None = None,
                 session: CoffeeSession | None = None,
                 on_telemetry: Callable[[dict], None] | None = None,
                 logger: Callable[[str], None] | None = None):
        self.source = source
        self.driver = driver
        self.dry_run = dry_run
        self.session = session
        self.stop = stop_event or threading.Event()
        self.on_telemetry = on_telemetry
        self.logger = logger
        self.plan = CoffeePlan()
        self._hold = ExitStack()
        self._last_update = 0.0
        self._last_stage = ""
        self._round_index = 1
        self._round_total = 1
        self._last_balance: int | None = None

    def close(self) -> None:
        self._hold.close()
        if self.source is not None:
            self.source.close()

    def _status(self, stage: str, message: str) -> None:
        if self.logger:
            self.logger("咖啡工坊 · " + message)
        if self.on_telemetry:
            self.on_telemetry({
                "screen_state": "coffee_" + stage,
                "coffee": {"stage": stage, "round": self._round_index, "rounds": self._round_total},
            })

    def _guard(self) -> None:
        self.driver.check_failsafe()
        if self.stop.is_set():
            raise InterruptedError
        if not self.driver.is_game_focused():
            raise FocusLost("游戏已切到后台")

    def _read(self, observe):
        self._guard()
        rgb = self.source.capture_rgb()
        result = observe(self.source.ocr.rapid, rgb)
        self._guard()
        return result

    def _select_level(self, level: CoffeeLevel) -> bool:
        """Switch tabs and select a ticket at most once each, confirming on two frames."""
        if self.dry_run:
            return False
        self._status("selecting", f"正在核对「{level.zh}」")

        def confirmed(allowed: set[str], attempts: int) -> str:
            previous = ""
            for attempt in range(attempts):
                if attempt and self.stop.wait(0.12):
                    return ""
                current = self._read(lambda reader, rgb: menu_action(reader, rgb, level))
                if current == previous and current in allowed:
                    return current
                previous = current
            return ""

        action = confirmed({"daily", "peak", "select", "start"}, 2)
        if action in ("daily", "peak"):
            self.driver.click(419 if action == "peak" else 175, 123, reason="coffee_tab")
            action = confirmed({"select", "start"}, 8)
        if action == "select":
            self.driver.click(*level_center(level), reason="coffee_level")
            action = confirmed({"start"}, 8)
        return action == "start"

    def _enter_level(self, level: CoffeeLevel) -> bool:
        if not self._select_level(level):
            return False
        point = (1644, 941) if level == PEAK else (1667, 932)
        self.driver.click(*point, reason="coffee_start")
        return True

    def _select_one_peak_unit(self) -> bool:
        """Only decrement a confirmed quantity, waiting for each exact change."""
        if self.dry_run:
            return False
        expected = previous = None
        for _ in range(32):
            if self.stop.wait(0.12):
                return False
            count = self._read(read_peak_quantity)
            if count is None or count != previous:
                previous = count
                continue
            if expected and count != expected:
                return False
            selected, maximum = count
            if selected == 1:
                return True
            self.driver.click(795, 525, reason="coffee_reduce_quantity")
            expected, previous = (selected - 1, maximum), None
        return False

    def _claim_once(self, session: CoffeeSession) -> str:
        """No re-clicks, accepting popups or buying Free Time."""
        if self.dry_run or not session.claim:
            return "unclaimed"

        def observe(reader, rgb):
            return read_settlement(reader, rgb, session.level)

        self._status("claiming", "正在核对奖励、行程余额和消耗")
        if session.level == PEAK:
            previous = None
            for _ in range(10):
                if self.stop.wait(0.18):
                    return "stopped"
                summary = self._read(read_peak_summary)
                if summary and previous == summary:
                    self.driver.click(960, 825, reason="coffee_peak_summary")
                    break
                previous = summary
            else:
                self._status("unclaimed", "未确认峰值营业评分页，未领奖")
                return "unclaimed"
            if not self._select_one_peak_unit():
                self._status("unclaimed", "未确认峰值营业奖励已选 1 份，未领奖")
                return "unclaimed"
        previous = None
        for _ in range(10):
            if self.stop.wait(0.15):
                return "stopped"
            current = self._read(observe)
            if current and current == previous and current[0] == "claim":
                break
            previous = current
        else:
            self._status("unclaimed", "未确认领奖按钮、消耗或行程余额，未领奖")
            return "unclaimed"
        self.driver.click(1299, 989, reason="coffee_claim")
        for _ in range(12):
            if self.stop.wait(0.18):
                return "stopped"
            after = self._read(observe)
            if after == ("received", current[1] - session.level.cost):
                self._last_balance = after[1]
                self._status("claimed", f"已领取本局奖励，消耗 {session.level.cost} 空闲行程")
                return "claimed"
        self._status("uncertain", "已点一次领取，未确认到账，请检查游戏结算页")
        return "uncertain"

    def _leave_settlement(self, session: CoffeeSession) -> bool:
        """Return from the claimed result page to the workshop menu, confirmed by OCR."""
        if self.dry_run:
            return False
        self._status("exiting", "正在返回选关页")
        current = self._read(lambda reader, rgb: read_settlement(reader, rgb, session.level))
        if current != ("received", self._last_balance):
            self._status("unclaimed", "未确认已领奖的结算页，未返回选关页")
            return False
        self.driver.click(706, 990, reason="coffee_exit")
        deadline = time.monotonic() + 8
        previous = ""
        while time.monotonic() < deadline:
            if self.stop.wait(0.15):
                return False
            action = self._read(lambda reader, rgb: menu_action(reader, rgb, session.level))
            if action and action == previous:
                return True
            previous = action
        self._status("menu_error", "未确认咖啡工坊选关页，已停止")
        return False

    def step_once(self, frame: CoffeeFrame, now: float) -> CoffeeAction:
        action = self.plan.next(frame, now)
        if not self.dry_run:
            if action.kind == "release":
                self._hold.close()
            elif action.kind == "hold":
                self._hold.enter_context(self.driver.hold(1726, 895, action.item))
            elif action.kind == "click":
                if action.item == "next":
                    point = (1650, 989)
                else:
                    i = PANELS[frame.stage].index(action.item)
                    point = (1506 + 145 * (i % 3), 271 + 226 * (i // 3))
                self.driver.click(*point, reason=action.item)
                if action.retry and self.logger:
                    target = "下一步" if action.item == "next" else "材料选项"
                    self.logger(f"咖啡工坊 · 订单和选项未变化，已补点{target}（{action.retry}/2）")
        if self.on_telemetry and (now - self._last_update >= 0.15 or frame.stage != self._last_stage
                                  or action.kind != "wait"):
            self._last_update, self._last_stage = now, frame.stage
            self.on_telemetry({
                "screen_state": "coffee_" + frame.stage,
                "coffee": {"stage": frame.stage, "order": frame.order or self.plan.order,
                           "selected": sorted(frame.selected), "position": frame.position,
                           "target": frame.target, "round": self._round_index,
                           "rounds": self._round_total},
            })
        return action

    def _run_round(self, session: CoffeeSession | None) -> str:
        self.plan = CoffeePlan()
        self._hold = ExitStack()
        started = False
        brewed = False
        launch_deadline = None
        last_progress = time.monotonic()

        def wait_for_focus() -> None:
            if started:
                raise FocusLost("游戏已切到后台")
            if self.on_telemetry and self._last_stage != "paused_unfocused":
                self.on_telemetry({"screen_state": "paused_unfocused", "coffee": None})
            self._last_stage = "paused_unfocused"
            self.stop.wait(0.15)

        if session:
            if not self._enter_level(session.level):
                self._status("menu_error", f"未能确认「{session.level.zh}」可开局，请检查游戏选关页和解锁状态")
                return "menu_error"
            launch_deadline = time.monotonic() + 30
            self._status("loading", "已点击「开始制作」，等待第一张订单")
        while not self.stop.is_set():
            self.driver.check_failsafe()
            if launch_deadline is not None and not started and time.monotonic() >= launch_deadline:
                self._status("timeout", "等待首张订单超时，未重复开局")
                return "timeout"
            if not self.driver.is_game_focused():
                wait_for_focus()
                continue
            rgb = self.source.capture_rgb()
            frame = read_coffee_frame(rgb)
            if self.stop.is_set():
                break
            if not self.driver.is_game_focused():
                wait_for_focus()
                continue
            now = time.monotonic()
            if not started and frame.stage != "unknown":
                started, last_progress = True, now
            action = self.step_once(frame, now)
            if action.kind == "release" and action.item == "heat" and frame.stage == "heat":
                brewed = True
            if action.kind == "stop":
                if session and session.claim and not self.dry_run and (brewed or self.plan.served_directly):
                    return self._claim_once(session)
                if session and session.claim:
                    self._status("unclaimed", "未确认本局制作记录，未领奖")
                    return "unclaimed"
                if self.logger:
                    self.logger("咖啡工坊 · 营业完成，已停止")
                return "complete"
            if action.kind != "wait":
                last_progress = now
            if started and not self.dry_run and now - last_progress > 12:
                self._status("stalled", "未确认下一步，已停止。请检查当前订单和选项")
                return "stalled"
            self.stop.wait(0.008 if frame.stage in ("heat", "froth") else 0.04)
        return "stopped"

    def run(self) -> None:
        session, self.session = self.session, None
        try:
            if not session:
                self._run_round(None)
                return
            self._round_total = session.rounds
            for index in range(session.rounds):
                if self.stop.is_set():
                    break
                self._round_index = index + 1
                outcome = self._run_round(session)
                self._hold.close()
                if outcome != "claimed":
                    break
                if session.rounds <= 1:
                    break
                balance = self._last_balance
                if balance is None or balance < session.level.cost:
                    remaining = "未知" if balance is None else str(balance)
                    self._status("stamina_empty", f"空闲行程不足 {session.level.cost}，已结束（剩余 {remaining}）")
                    break
                if index + 1 >= session.rounds:
                    self._status("loop_done", f"已完成 {session.rounds} 局，已停止")
                    break
                self._status("round_wait", f"第 {index + 1}/{session.rounds} 局完成，准备下一局")
                if not self._leave_settlement(session):
                    break
        except InterruptedError:
            pass
        except (FailsafeTriggered, FocusLost, UnsupportedViewport) as exc:
            self._status("interrupted", f"操作已停止 · {exc}")
        finally:
            self.close()
