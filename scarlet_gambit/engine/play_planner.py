"""Goal-aware play enumeration and Monte Carlo EV discard planner."""

from __future__ import annotations

import itertools
import random
from collections import Counter
from dataclasses import replace
from typing import Sequence

from .models import (
    EVEN_RANKS,
    ODD_RANKS,
    OwnedInformant,
    PlayDecision,
    PlayingCard,
    RoundState,
    ScoreBreakdown,
)
from .scoring import ScoringEngine, suit_equivalence_groups


# Highest chip ranks for each natural hand in a single standard deck.
# An ace-high non-straight flush must omit at least one ten-point card.
_TOP_HANDS = tuple(
    tuple(PlayingCard(rank, "moon" if suited else ("moon", "rose", "snowflake", "feather")[i % 4])
          for i, rank in enumerate(ranks.split()))
    for ranks, suited in (
        ("A", False), ("A A", False), ("A A K K", False), ("A A A", False),
        ("A K Q J 10", False), ("A K Q J 9", True), ("A A A K K", False),
        ("A A A A", False), ("A K Q J 10", True),
    )
)


def final_play_ceiling(scoring: ScoringEngine, state: RoundState) -> int | None:
    """Optimistic single-play bound when effects only depend on natural hand types.

    Allow even exhausted ranks. A missing bound never rules out an action.
    """
    if (state.plays_left != 1 or state.opponent.deck_preset != "standard_52"
            or state.deck_insignia_count or state.deck_chaos_count or state.deck_insignia_types
            or any(c.insignia for c in (*state.hand, *state.deck_remaining))):
        return None
    for inst in state.informants:
        card = scoring.card_db.get(inst.card_id)
        if not card or inst.growth_unconfirmed:
            return None
        for effect in card.effects:
            if effect.get("trigger") == "on_round_end":
                continue
            if (effect.get("trigger") != "on_hand_played"
                    or effect.get("op") not in {"add_chips", "add_mult", "mul_mult", "scale_stat",
                                                "add_scaled_chips", "add_scaled_mult", "mul_scaled_mult",
                                                "add_chips_per_remaining_discard", "grant_clues"}
                    or effect.get("basis")
                    or set(effect.get("condition") or {}) - {"contains_hand", "hand_type", "scoring_count_eq",
                                                            "is_last_play", "remaining_discards_gte"}):
                return None
    return max(scoring.score_play(cards, hand_levels=state.hand_levels, informants=state.informants,
                                  plays_left=1, discards_left=state.discards_left).total_score
               for cards in _TOP_HANDS)


class PlayPlanner:
    """Chooses optimal Play or Discard actions using exact scoring + Monte Carlo EV."""

    def __init__(
        self,
        scoring: ScoringEngine | None = None,
        mc_samples: int = 120,
    ):
        self.scoring = scoring or ScoringEngine()
        self.mc_samples = mc_samples

    def _owned_ids(self, informants: Sequence[OwnedInformant]) -> set[str]:
        return {inf.card_id for inf in informants}

    def _subset_priority_score(
        self,
        br: ScoreBreakdown,
        played: list[PlayingCard],
        held: list[PlayingCard],
        state: RoundState,
        owned_ids: set[str],
    ) -> float:
        """Secondary value of a play beyond raw chips*mult (scaling, clues, preservation)."""
        bonus = 0.0
        remaining_rounds = max(1, state.total_rounds - state.round_num + 1)
        # Permanent scaling gains are worth a lot across remaining rounds
        bonus += br.scaling_mult_gained * (45.0 * remaining_rounds)
        bonus += br.scaling_chips_gained * (12.0 * remaining_rounds)
        if br.hand_upgrade_triggered:
            bonus += 180.0 * remaining_rounds
        bonus += br.clues_gained * 80.0

        # Favor keeping bind/lurk cards safely in hand
        for hc in held:
            if hc.insignia == "bind":
                bonus += 40.0
            elif hc.insignia == "lurk":
                bonus += 25.0
        # Slight penalty for risking Sacrifice card destruction on an easy win
        for pc in played:
            if pc.insignia == "sacrifice":
                bonus -= 60.0
        bonus += 5.0 * br.discards_gained
        if br.random_insignia_indices:
            bonus += 35.0
        # Slightly prefer spending fewer high cards if tied (unless unscored/radiation wants padding)
        if not ({"inf_radiation", "inf_solitary_crown", "inf_discarded_crown"} & owned_ids):
            bonus -= sum(pc.chip_value for pc in played) * 0.25
        return bonus

    def _fast_candidate_subsets(
        self,
        hand: list[PlayingCard],
        four_card_fs: bool,
        want_padding: bool,
        shortcut_straight: bool = False,
        merged_suits: Sequence[Sequence[str]] = (),
    ) -> list[tuple[int, ...]]:
        """Generate ~10-18 highest-potential 1..5 card subsets for fast Monte Carlo inner loops."""
        n = len(hand)
        if n <= 5:
            return [tuple(range(n))]

        seen: set[tuple[int, ...]] = set()
        out: list[tuple[int, ...]] = []

        def add(idxs: Sequence[int]) -> None:
            t = tuple(sorted(idxs))
            if t and len(t) <= 5 and t not in seen:
                seen.add(t)
                out.append(t)

        def pad_to_five(core: list[int]) -> list[int]:
            if len(core) >= 5:
                return core[:5]
            core_set = set(core)
            # Pick lowest-value cards as padding (or highest if radiation scores all)
            extras = [i for i in range(n) if i not in core_set]
            extras.sort(key=lambda i: hand[i].chip_value, reverse=want_padding)
            return core + extras[: 5 - len(core)]

        needed_fs = 4 if four_card_fs else 5
        # 1. Rank groups
        by_rank: dict[int, list[int]] = {}
        for i, c in enumerate(hand):
            if not c.is_chaos:
                by_rank.setdefault(c.rank_value, []).append(i)
        groups = sorted(by_rank.items(), key=lambda kv: (len(kv[1]), kv[0]), reverse=True)

        if groups:
            # Best pair / trips / quads / full house / two pair
            g0 = groups[0][1]
            add(g0[:4])
            if want_padding:
                add(pad_to_five(g0[:4]))
            if len(groups) >= 2:
                g1 = groups[1][1]
                if len(g0) >= 3 and len(g1) >= 2:
                    add(g0[:3] + g1[:2])  # Full house
                if len(g0) >= 2 and len(g1) >= 2:
                    add(g0[:2] + g1[:2])  # Two pair
                    if want_padding:
                        add(pad_to_five(g0[:2] + g1[:2]))
            # High card
            highest = max(range(n), key=lambda i: hand[i].rank_value)
            add([highest])
            if want_padding:
                add(pad_to_five([highest]))

        # 2. Flushes
        for suit_group in suit_equivalence_groups(merged_suits):
            matched = [i for i, c in enumerate(hand) if (not c.is_chaos) and (c.suit in suit_group or c.is_wild_suit)]
            if len(matched) >= needed_fs:
                matched.sort(key=lambda i: hand[i].chip_value, reverse=True)
                add(matched[:5])
                if needed_fs == 4 and len(matched) == 4 and want_padding:
                    add(pad_to_five(matched[:4]))

        # 3. Straights (top run, supporting Leap/Shortcut gaps of 1)
        val_best: dict[int, int] = {}
        for i, c in enumerate(hand):
            if c.is_chaos:
                continue
            v = c.rank_value
            if v not in val_best or hand[i].insignia is not None:
                val_best[v] = i
        vals = set(val_best.keys())
        if not shortcut_straight:
            for top in range(14, needed_fs - 1, -1):
                run = list(range(top, top - needed_fs, -1))
                if all(r in vals for r in run):
                    idxs = [val_best[r] for r in run]
                    add(idxs)
                    if len(idxs) < 5 and want_padding:
                        add(pad_to_five(idxs))
                    break
            low_run = [14] + list(range(2, needed_fs + 1))
            if all(r in vals for r in low_run):
                add([val_best[r] for r in low_run])
        else:
            ordered = sorted(vals, reverse=True)
            chain: list[int] = []
            for r in ordered:
                if not chain or 1 <= (chain[-1] - r) <= 2:
                    chain.append(r)
                    if len(chain) >= needed_fs:
                        idxs = [val_best[x] for x in chain[:needed_fs]]
                        add(idxs)
                        if len(idxs) < 5 and want_padding:
                            add(pad_to_five(idxs))
                        break
                else:
                    chain = [r]
            if 14 in vals:
                # Ascend strictly from Ace-low (1) so higher straights never break before including Ace!
                low_asc = sorted((vals - {14}) | {1})
                lchain = [1]
                for r in low_asc[1:]:
                    if 1 <= (r - lchain[-1]) <= 2:
                        lchain.append(r)
                        if len(lchain) >= needed_fs:
                            idxs = [val_best[14 if x == 1 else x] for x in lchain[:needed_fs]]
                            add(idxs)
                            if len(idxs) < 5 and want_padding:
                                add(pad_to_five(idxs))
                            break
                    else:
                        break

        # 4. Chaos cards combo
        chaos = [i for i, c in enumerate(hand) if c.is_chaos]
        if chaos:
            add(pad_to_five(chaos[:5]))

        return out or [(0,)]

    def best_play_exact(
        self,
        state: RoundState,
        plays_left_override: int | None = None,
        discards_left_override: int | None = None,
    ) -> tuple[tuple[int, ...], ScoreBreakdown, list[tuple[tuple[int, ...], ScoreBreakdown]]]:
        """Exhaustively score all 1..5 card subsets of state.hand."""
        hand = state.hand
        n = len(hand)
        plays_left = state.plays_left if plays_left_override is None else plays_left_override
        discards_left = state.discards_left if discards_left_override is None else discards_left_override
        owned_ids = self._owned_ids(state.informants)

        all_results: list[tuple[tuple[int, ...], ScoreBreakdown]] = []
        best_win: tuple[tuple[int, float, float], tuple[int, ...], ScoreBreakdown] | None = None
        best_any: tuple[float, tuple[int, ...], ScoreBreakdown] | None = None
        deficit = state.deficit
        target_verified = bool(state.score_target_verified)

        max_k = min(5, n)
        for k in range(1, max_k + 1):
            for combo in itertools.combinations(range(n), k):
                played = [hand[i] for i in combo]
                combo_set = set(combo)
                held = [hand[i] for i in range(n) if i not in combo_set]
                br = self.scoring.score_play(
                    played,
                    held=held,
                    hand_levels=state.hand_levels,
                    informants=state.informants,
                    plays_left=plays_left,
                    discards_left=discards_left,
                    consecutive_high_card=state.consecutive_high_card,
                    deck_chaos_count=state.deck_chaos_count,
                    deck_insignia_types=state.deck_insignia_types,
                    deck_insignia_count=state.deck_insignia_count,
                    deck_shortfall=state.deck_shortfall,
                )
                all_results.append((combo, br))
                sec = self._subset_priority_score(br, played, held, state, owned_ids)

                if target_verified and br.total_score >= deficit:
                    # Only prefer a lower-scoring winning hand when it grants real permanent/economy
                    # upside (scaling/clues/upgrade/insignia) AND clears deficit with >=25% headroom.
                    # Never downgrade a Pair (e.g. 8850) to a High Card (1980) just for tiny chip savings.
                    has_real_upside = (
                        br.scaling_mult_gained > 0
                        or br.scaling_chips_gained > 0
                        or br.hand_upgrade_triggered is not None
                        or br.clues_gained > 0
                        or br.discards_gained > 0
                        or bool(br.random_insignia_indices)
                    )
                    if has_real_upside and br.total_score >= deficit * 1.25:
                        win_key = (1, sec, float(br.total_score))
                    else:
                        win_key = (0, float(br.total_score) + sec * 0.35, float(br.total_score))
                    if best_win is None or win_key > best_win[0]:
                        best_win = (win_key, combo, br)

                # Non-winning objective: raw score + modest scaling tie-breaker
                any_key = br.total_score + sec * 0.35
                if best_any is None or any_key > best_any[0]:
                    best_any = (any_key, combo, br)

        if best_win is not None:
            return best_win[1], best_win[2], all_results
        assert best_any is not None
        return best_any[1], best_any[2], all_results

    def _best_play_fast_score(
        self,
        hand: list[PlayingCard],
        state: RoundState,
        four_card_fs: bool,
        want_padding: bool,
        discards_left: int,
        shortcut_straight: bool = False,
        merged_suits: Sequence[Sequence[str]] = (),
    ) -> tuple[int, float]:
        """Fast best playable score (and secondary bonus) for MC rollouts."""
        subsets = self._fast_candidate_subsets(
            hand,
            four_card_fs=four_card_fs,
            want_padding=want_padding,
            shortcut_straight=shortcut_straight,
            merged_suits=merged_suits,
        )
        best_score = -1
        best_val = -1.0
        n = len(hand)
        for combo in subsets:
            played = [hand[i] for i in combo]
            cset = set(combo)
            held = [hand[i] for i in range(n) if i not in cset]
            br = self.scoring.score_play(
                played,
                held=held,
                hand_levels=state.hand_levels,
                informants=state.informants,
                plays_left=state.plays_left,
                discards_left=discards_left,
                consecutive_high_card=state.consecutive_high_card,
                deck_chaos_count=state.deck_chaos_count,
                deck_insignia_types=state.deck_insignia_types,
                deck_insignia_count=state.deck_insignia_count,
                deck_shortfall=state.deck_shortfall,
            )
            val = br.total_score + br.scaling_mult_gained * 35.0 + br.scaling_chips_gained * 10.0
            if val > best_val:
                best_val = val
                best_score = br.total_score
        return best_score, best_val

    def _generate_discard_candidates(self, state: RoundState) -> list[tuple[int, ...]]:
        """Generate focused, high-leverage discard candidates (1..5 cards)."""
        hand = state.hand
        n = len(hand)
        owned_ids = self._owned_ids(state.informants)
        candidates: list[tuple[int, ...]] = []
        seen: set[tuple[int, ...]] = set()

        def add_keep(keep: set[int]) -> None:
            disc = [i for i in range(n) if i not in keep]
            if not disc:
                return
            # Cap discard at 5 cards (drop lowest chip cards first)
            if len(disc) > 5:
                disc.sort(key=lambda i: (hand[i].insignia is not None, hand[i].chip_value))
                disc = disc[:5]
            t = tuple(sorted(disc))
            if t not in seen:
                seen.add(t)
                candidates.append(t)

        # Protect held-in-hand Lurk/Bind cards when building discard lists
        protected = {i for i, c in enumerate(hand) if c.insignia in ("lurk", "bind")}
        mods = self.scoring.active_rules(state.informants)

        # 1. Flush chases for any suit (or merged suit group) with >= 3 cards (or >= 2 if Flush is upgraded / flush informants owned)
        flush_boosted = (
            state.hand_levels.get("flush", 1) >= 2
            or bool(mods["merged_suits"])
            or bool(owned_ids & {"inf_bloodline_crown", "inf_shared_joy_crown", "inf_crescent_crown", "inf_gale_crown", "inf_frost_crown", "inf_bloodrose_crown", "inf_clemency"})
        )
        min_suit = 2 if flush_boosted else 3
        for suit_group in suit_equivalence_groups(mods["merged_suits"]):
            matched = {i for i, c in enumerate(hand) if (not c.is_chaos) and (c.suit in suit_group or c.is_wild_suit)}
            if len(matched) >= min_suit and len(matched) < n:
                add_keep(matched | protected)

        # 2. Keep pairs / two pairs / trips / quads -> chase Full House / Four of a Kind
        by_rank: dict[int, list[int]] = {}
        for i, c in enumerate(hand):
            if not c.is_chaos:
                by_rank.setdefault(c.rank_value, []).append(i)
        groups = sorted(by_rank.items(), key=lambda kv: (len(kv[1]), kv[0]), reverse=True)
        if groups and len(groups[0][1]) >= 2:
            top_keep = set(groups[0][1]) | protected
            add_keep(top_keep)
            if len(groups) >= 2 and len(groups[1][1]) >= 2:
                add_keep(set(groups[0][1]) | set(groups[1][1]) | protected)

        # 3. Straight chase (best 3-4 card window; wider span <= 8 with Leap / shortcut_straight)
        val_to_idx: dict[int, int] = {}
        for i, c in enumerate(hand):
            if not c.is_chaos and c.rank_value not in val_to_idx:
                val_to_idx[c.rank_value] = i
        best_win_keep: set[int] = set()
        if not mods["shortcut_straight"]:
            for start in range(2, 11):
                window = set(range(start, start + 5))
                hit = {val_to_idx[v] for v in window if v in val_to_idx}
                if len(hit) > len(best_win_keep):
                    best_win_keep = hit
        else:
            vals_all = sorted(val_to_idx.keys())
            seqs = [vals_all]
            if 14 in val_to_idx:
                seqs.append([1] + [v for v in vals_all if v != 14])
            best_score: tuple[int, int] = (0, -99)
            for seq in seqs:
                for idx_s, lo in enumerate(seq):
                    in_span = [v for v in seq[idx_s:] if v - lo <= 8]
                    if len(in_span) < 3:
                        continue
                    kept = in_span[:4]
                    bridges = sum(max(0, (kept[k] - kept[k - 1] - 1) // 2) for k in range(1, len(kept)))
                    cand_score = (len(kept), -bridges)
                    if cand_score > best_score:
                        best_score = cand_score
                        best_win_keep = {val_to_idx[14 if v == 1 else v] for v in kept}
        if len(best_win_keep) >= 3:
            add_keep(best_win_keep | protected)

        # 4. Synergy card keepers (Face / Odd / Even)
        if (not mods["all_cards_are_face"]) and (owned_ids & {"inf_debut", "inf_high_society", "inf_encore"}):
            faces = {i for i, c in enumerate(hand) if c.is_face}
            if 1 <= len(faces) < n:
                add_keep(faces | protected)
        if "inf_wonder_crown" in owned_ids:
            odds = {i for i, c in enumerate(hand) if c.rank in ODD_RANKS}
            if 2 <= len(odds) < n:
                add_keep(odds | protected)
        if "inf_convergence_crown" in owned_ids:
            evens = {i for i, c in enumerate(hand) if c.rank in EVEN_RANKS}
            if 2 <= len(evens) < n:
                add_keep(evens | protected)

        # 5. Pure discard of 3, 4, or 5 weakest cards (keep highest ranks)
        ranked_idxs = sorted(range(n), key=lambda i: (hand[i].insignia is not None, hand[i].rank_value))
        for drop_k in (3, 4, 5):
            if drop_k < n:
                keep = set(ranked_idxs[drop_k:]) | protected
                add_keep(keep)

        # 6. Commoner's Chronicle: discard 2+ insignia cards for +5 clues if safe
        if "inf_commoners_chronicle" in owned_ids:
            ins_idxs = [i for i, c in enumerate(hand) if c.insignia is not None]
            if len(ins_idxs) >= 2:
                t = tuple(sorted(ins_idxs[:5]))
                if t not in seen:
                    seen.add(t)
                    candidates.append(t)

        return candidates

    def _finish_from_hand(
        self, state: RoundState, best: tuple[int, ...],
        plays: list[tuple[tuple[int, ...], ScoreBreakdown]],
    ) -> tuple[PlayDecision | None, int | None]:
        """Compare opening types with the exact best finish from cards kept in hand."""
        # Bound work on large hands. Include the preferred lead and the top scoring
        # representative of each type, preferring to preserve unscored cards on ties.
        leads = [best]
        types = set()
        for indices, result in sorted(plays, key=lambda p: (-p[1].total_score, len(p[0]))):
            if result.hand_type not in types:
                types.add(result.hand_type)
                if indices != best:
                    leads.append(indices)
        ceiling = None
        for lead in leads:
            held = [c for i, c in enumerate(state.hand) if i not in lead]
            copies = [inst.clone() for inst in state.informants]
            first = self.scoring.score_play(
                [state.hand[i] for i in lead], held=held, hand_levels=state.hand_levels,
                informants=copies, plays_left=2, discards_left=state.discards_left,
                consecutive_high_card=state.consecutive_high_card, deck_chaos_count=state.deck_chaos_count,
                deck_insignia_types=state.deck_insignia_types, deck_insignia_count=state.deck_insignia_count,
                deck_shortfall=state.deck_shortfall, mutate_informants=True,
            )
            levels = dict(state.hand_levels)
            if upgrade := first.hand_upgrade_triggered:
                levels[upgrade] = levels.get(upgrade, 1) + 1
            tail = replace(
                state, hand=held, hand_levels=levels, informants=copies, plays_left=1,
                score_current=state.score_current + first.total_score,
                discards_left=state.discards_left + first.discards_gained,
                consecutive_high_card=state.consecutive_high_card + 1 if first.hand_type == "high_card" else 0,
            )
            if lead == best:
                ceiling = final_play_ceiling(self.scoring, tail)
            if not held:
                continue
            _, last, _ = self.best_play_exact(tail)
            if last.total_score >= tail.deficit:
                return PlayDecision(
                    action="play", indices=lead, hand_type=first.hand_type, expected_score=float(first.total_score),
                    reason=f"two plays in hand: {first.total_score} + {last.total_score} >= {state.deficit}",
                ), ceiling
        return None, ceiling

    def choose_action(
        self,
        state: RoundState,
        rng: random.Random | None = None,
    ) -> PlayDecision:
        """Choose optimal Play or Discard action for the current round state."""
        if not state.hand:
            return PlayDecision(action="play", indices=(), hand_type="high_card", expected_score=0.0, reason="empty hand")

        local_rng = rng or random.Random(42)
        owned_ids = self._owned_ids(state.informants)
        mods = self.scoring.active_rules(state.informants)
        deficit = state.deficit

        best_idxs, best_br, all_plays = self.best_play_exact(state)

        # 1. Immediate one-shot win -> take it ONLY when target score is verified
        if state.score_target_verified and best_br.total_score >= deficit:
            return PlayDecision(
                action="play",
                indices=best_idxs,
                hand_type=best_br.hand_type,
                expected_score=float(best_br.total_score),
                reason=f"one-shot clear ({best_br.total_score} >= {deficit})",
            )

        # 2. Check Last Stand staging: if we have plays_left > 1 and can't one-shot now,
        # check if our current strongest hand would one-shot on the final play (x3 mult).
        if "inf_last_stand" in owned_ids and state.plays_left > 1 and state.discards_left == 0:
            last_idxs, last_br, _ = self.best_play_exact(state, plays_left_override=1)
            if last_br.total_score >= deficit and best_br.total_score * state.plays_left < deficit:
                # Play a 1-card throwaway NOT in last_idxs so we keep the winning hand for plays_left==1
                keep_set = set(last_idxs)
                junk = [i for i in range(len(state.hand)) if i not in keep_set]
                if junk:
                    junk.sort(key=lambda i: state.hand[i].chip_value)
                    throw_idx = (junk[0],)
                    t_br = self.scoring.score_play(
                        [state.hand[junk[0]]],
                        held=[state.hand[i] for i in range(len(state.hand)) if i != junk[0]],
                        hand_levels=state.hand_levels,
                        informants=state.informants,
                        plays_left=state.plays_left,
                        discards_left=state.discards_left,
                    )
                    return PlayDecision(
                        action="play",
                        indices=throw_idx,
                        hand_type=t_br.hand_type,
                        expected_score=float(t_br.total_score),
                        reason=f"stage combo for Last Stand x3 ({last_br.total_score} >= {deficit})",
                    )

        ceiling = None
        if state.score_target_verified and state.plays_left == 2:
            finish, ceiling = self._finish_from_hand(state, best_idxs, all_plays)
            if finish:
                return finish
        losing_lead = ceiling is not None and best_br.total_score + ceiling < deficit

        # 3. Consider Monte Carlo EV Discard when discards_left > 0 and deck has unseen cards
        if state.discards_left > 0 and state.deck_remaining:
            needed_per_play = deficit / max(1, state.plays_left)
            # Check Asceticism (苦修) protection: keep discards_left >= 3 unless we're genuinely threatened
            protect_asceticism = (
                "inf_asceticism" in owned_ids
                and state.discards_left <= 3
                and best_br.total_score * state.plays_left >= deficit * 1.15
            )
            # Check Cornered Crown (穷途之冠) protection: keep discards_left >= 2 (+15 mult across remaining plays!)
            protect_cornered = (
                "inf_cornered_crown" in owned_ids
                and state.plays_left > 1
                and state.discards_left == 2
                and best_br.total_score * state.plays_left >= deficit * 0.95
            )
            # Also don't waste discards if our current play easily beats per-play pace (unless we can chase 1-shot!)
            off_pace = best_br.total_score < needed_per_play * 1.10
            should_evaluate_discard = losing_lead or (
                not protect_asceticism and not protect_cornered and best_br.total_score < deficit
                and (off_pace or state.plays_left == 1 or state.discards_left >= 2)
            )

            if should_evaluate_discard:
                want_padding = bool(
                    owned_ids & {"inf_radiation", "inf_solitary_crown", "inf_discarded_crown", "inf_high_stability"}
                )
                candidates = self._generate_discard_candidates(state)
                deck = state.deck_remaining
                deck_len = len(deck)
                next_discards = state.discards_left - 1

                # Baseline: value of playing immediately (and keeping our discard intact)
                baseline_val = float(best_br.total_score)
                # Slight hurdle to prevent pointless 2-point micro-discards that waste a discard
                hurdle = max(25.0, baseline_val * 0.08)
                # Heavy hurdle if breaking Asceticism's 3-discard threshold
                if "inf_asceticism" in owned_ids and state.discards_left == 3:
                    hurdle += max(200.0, deficit * 0.30)
                # Multi-play penalty if breaking Cornered Crown's >=2 discard threshold (+15 mult lost across remaining plays!)
                if "inf_cornered_crown" in owned_ids and state.discards_left == 2 and state.plays_left > 1:
                    x_factor = 1.0
                    for inf in state.informants:
                        if inf.edition == "delight":
                            x_factor *= 1.5
                        if inf.scaled_mul_mult > 1.0:
                            x_factor *= inf.scaled_mul_mult
                    lost_per_play = max(best_br.chips, 80.0) * 15.0 * x_factor
                    hurdle += lost_per_play * (state.plays_left - 1)

                best_disc_ev = -1.0
                best_disc: tuple[int, ...] | None = None
                best_disc_win_rate = 0.0
                best_win_disc: tuple[int, ...] | None = None
                best_win_rate = 0.0
                best_win_ev = -1.0
                preserving_disc = None
                preserving_ev = -1.0

                samples = self.mc_samples
                for disc in candidates:
                    disc_set = set(disc)
                    kept = [state.hand[i] for i in range(len(state.hand)) if i not in disc_set]
                    draw_k = len(disc)
                    if draw_k <= 0 or draw_k > deck_len:
                        continue

                    # Betrayer bonus for discarding face cards (all non-chaos cards count when Ensemble is owned)
                    betrayer_bonus = 0.0
                    if "inf_betrayer" in owned_ids:
                        face_disc = sum(
                            1
                            for i in disc
                            if (not state.hand[i].is_chaos)
                            and (mods["all_cards_are_face"] or state.hand[i].is_face)
                        )
                        betrayer_bonus = face_disc * 5.0 * 4.0

                    # Commoner's Chronicle bonus
                    chronicle_bonus = 0.0
                    if "inf_commoners_chronicle" in owned_ids:
                        ins_disc = sum(1 for i in disc if state.hand[i].insignia is not None)
                        if ins_disc >= 2:
                            chronicle_bonus = 120.0

                    total_ev = 0.0
                    wins = 0
                    for _ in range(samples):
                        drawn = local_rng.sample(deck, draw_k)
                        sim_hand = kept + drawn
                        sc, val = self._best_play_fast_score(
                            sim_hand,
                            state,
                            four_card_fs=mods["four_card_flush_straight"],
                            want_padding=want_padding,
                            discards_left=next_discards,
                            shortcut_straight=mods["shortcut_straight"],
                            merged_suits=mods["merged_suits"],
                        )
                        if sc >= deficit:
                            wins += 1
                            # Reward achieving one-shot win (saves a play = +1 clue + guarantees survival)
                            total_ev += max(val, float(deficit)) + 90.0
                        else:
                            total_ev += val

                    win_rate = wins / samples
                    ev = (total_ev / samples) + betrayer_bonus + chronicle_bonus
                    if losing_lead and disc_set.isdisjoint(best_idxs) and ev > preserving_ev:
                        preserving_ev, preserving_disc = ev, disc
                    if ev > best_disc_ev:
                        best_disc_ev = ev
                        best_disc = disc
                        best_disc_win_rate = win_rate
                    if (win_rate, ev) > (best_win_rate, best_win_ev):
                        best_win_rate = win_rate
                        best_win_ev = ev
                        best_win_disc = disc

                # Final-play survival objective: when playing immediately is a guaranteed loss,
                # maximize win probability instead of average score across losing outcomes.
                if (
                    state.plays_left == 1
                    and best_br.total_score < deficit
                    and best_win_disc is not None
                    and best_win_rate > 0.0
                ):
                    return PlayDecision(
                        action="discard",
                        indices=best_win_disc,
                        hand_type=best_br.hand_type,
                        expected_score=best_win_ev,
                        reason=(
                            f"final-play survival discard (win prob {best_win_rate:.0%}, "
                            f"EV {best_win_ev:.0f} vs losing play {baseline_val:.0f} < {deficit})"
                        ),
                    )

                if losing_lead and best_disc is not None:
                    keep = preserving_disc is not None and best_disc_ev <= baseline_val + hurdle
                    return PlayDecision(
                        action="discard", indices=preserving_disc if keep else best_disc,
                        hand_type=best_br.hand_type, expected_score=preserving_ev if keep else best_disc_ev,
                        reason=f"redraw before a losing lead: {best_br.total_score} + {ceiling} < {deficit}",
                    )

                if best_disc is not None and best_disc_ev > baseline_val + hurdle:
                    return PlayDecision(
                        action="discard",
                        indices=best_disc,
                        hand_type=best_br.hand_type,
                        expected_score=best_disc_ev,
                        reason=(
                            f"MC discard EV {best_disc_ev:.0f} > play {baseline_val:.0f} "
                            f"(1-shot prob {best_disc_win_rate:.0%})"
                        ),
                    )

        return PlayDecision(
            action="play",
            indices=best_idxs,
            hand_type=best_br.hand_type,
            expected_score=float(best_br.total_score),
            reason=f"best play {best_br.hand_type} ({best_br.total_score} / deficit {deficit})",
        )
