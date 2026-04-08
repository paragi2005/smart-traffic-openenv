"""
Typed models for the Smart Traffic Signal Control OpenEnv environment.
Uses dataclasses for type-safe serialization over HTTP.
"""
from dataclasses import dataclass, field, asdict
from typing import List


@dataclass
class TrafficAction:
    """Action: which lane gets the green signal."""
    lane: int  # 0=North, 1=South, 2=East, 3=West


@dataclass
class TrafficObservation:
    """Observation returned after each step."""
    north: int
    south: int
    east: int
    west: int
    current_green: int
    reward: float
    done: bool
    step_number: int
    total_cars: int

    @classmethod
    def from_env(cls, obs_list: list, reward: float, done: bool, info: dict):
        return cls(
            north=obs_list[0],
            south=obs_list[1],
            east=obs_list[2],
            west=obs_list[3],
            current_green=obs_list[4],
            reward=reward,
            done=done,
            step_number=info.get("total_steps", 0),
            total_cars=info.get("total_cars", 0),
        )

    def to_dict(self):
        return asdict(self)


@dataclass
class TrafficState:
    """Full environment state for debugging / evaluation."""
    lanes: List[int] = field(default_factory=list)
    current_green: int = -1
    difficulty: str = "medium"
    total_steps: int = 0
    max_steps: int = 100

    @classmethod
    def from_env(cls, env):
        return cls(
            lanes=env.lanes.tolist(),
            current_green=env.last_action,
            difficulty=env.difficulty,
            total_steps=env.total_steps,
            max_steps=env.max_steps,
        )

    def to_dict(self):
        return asdict(self)
