"""Zero-UI pure strategy engine for Scarlet Gambit."""

from .models import (
    OpponentConfig,
    OwnedInformant,
    PlayDecision,
    PlayingCard,
    RoundState,
    ScoreBreakdown,
    ShopDecision,
    ShopOffer,
    ShopState,
)
from .scoring import ScoringEngine
from .play_planner import PlayPlanner
from .shop_planner import ShopPlanner
from .simulator import HeadlessSimulator, SimulationReport

__all__ = [
    "OpponentConfig",
    "OwnedInformant",
    "PlayDecision",
    "PlayingCard",
    "RoundState",
    "ScoreBreakdown",
    "ShopDecision",
    "ShopOffer",
    "ShopState",
    "ScoringEngine",
    "PlayPlanner",
    "ShopPlanner",
    "HeadlessSimulator",
    "SimulationReport",
]
