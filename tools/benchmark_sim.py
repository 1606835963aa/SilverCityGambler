#!/usr/bin/env python3
"""Offline Monte Carlo strategy benchmark across difficulties I-VIII and opponents 01-06."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scarlet_gambit.engine.simulator import HeadlessSimulator


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Scarlet Gambit Strategy Engine offline.")
    parser.add_argument("--difficulties", nargs="+", default=["II", "IV", "VI", "VIII"])
    parser.add_argument("--opponent", default="red_rose")
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--mc-samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)

    sim = HeadlessSimulator(mc_samples=args.mc_samples)
    print("Automated shop rules: Data Leak enabled, target-requiring seals disabled")
    print(f"Benchmarking opponent={args.opponent}, games={args.games}, mc_samples={args.mc_samples}")
    print(f"{'Diff':<6} {'WinRate':<10} {'AvgRounds':<12} {'AvgPeakHand':<14} {'AvgClues':<10} {'Elapsed':<8}")
    print("-" * 66)
    for diff in args.difficulties:
        t0 = time.perf_counter()
        rep = sim.benchmark(difficulty=diff, opponent_id=args.opponent, games=args.games, base_seed=args.seed)
        dt = time.perf_counter() - t0
        print(
            f"{diff:<6} {rep.win_rate * 100:5.1f}% ({rep.wins}/{rep.games:<2}) "
            f"{rep.avg_rounds_cleared:5.2f}/{rep.sample_runs[0].total_rounds:<5} "
            f"{rep.avg_highest_hand:12.0f}  {rep.avg_final_clues:8.1f}  {dt:5.2f}s"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
