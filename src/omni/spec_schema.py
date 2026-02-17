"""JSON schema definition for gridworld environment specification.

This module defines the DSL that the LLM must output. The schema is intentionally
constrained to reduce failure modes and ensure all generated specs can be compiled
into valid environments.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class EntityType(str, Enum):
    """Types of entities that can exist in the gridworld."""

    WALL = "wall"
    GOAL = "goal"
    KEY = "key"
    DOOR = "door"
    HAZARD = "hazard"
    MOVING_OBSTACLE = "moving_obstacle"


class MovementPattern(str, Enum):
    """Movement patterns for moving obstacles."""

    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"
    PATROL = "patrol"  # Follows a fixed path
    RANDOM = "random"


class RewardEvent(str, Enum):
    """Events that can trigger rewards."""

    REACH_GOAL = "reach_goal"
    COLLECT_KEY = "collect_key"
    OPEN_DOOR = "open_door"
    HIT_HAZARD = "hit_hazard"
    HIT_OBSTACLE = "hit_obstacle"
    STEP_PENALTY = "step_penalty"
    WALL_BUMP = "wall_bump"


class TerminationCondition(str, Enum):
    """Conditions that can end an episode."""

    REACH_GOAL = "reach_goal"
    HIT_HAZARD = "hit_hazard"
    HIT_OBSTACLE = "hit_obstacle"
    MAX_STEPS = "max_steps"


class ObservationType(str, Enum):
    """Types of observations the agent can receive."""

    FULL_GRID = "full_grid"  # See entire grid
    EGOCENTRIC = "egocentric"  # See local patch around agent


class Position(BaseModel):
    """A position on the grid."""

    x: int = Field(ge=0, description="X coordinate (column)")
    y: int = Field(ge=0, description="Y coordinate (row)")


class Entity(BaseModel):
    """An entity placed on the grid."""

    type: EntityType
    position: Position
    # For keys and doors, they can be linked by color
    color: str | None = Field(
        default=None,
        pattern=r"^(red|blue|green|yellow)$",
        description="Color for key-door pairing",
    )
    # For moving obstacles
    movement: MovementPattern | None = None
    patrol_path: list[Position] | None = Field(
        default=None, max_length=10, description="Path for patrol movement"
    )

    @model_validator(mode="after")
    def validate_movement_config(self) -> "Entity":
        """Ensure moving obstacles have movement pattern."""
        if self.type == EntityType.MOVING_OBSTACLE:
            if self.movement is None:
                self.movement = MovementPattern.HORIZONTAL
            if self.movement == MovementPattern.PATROL and not self.patrol_path:
                raise ValueError("Patrol movement requires patrol_path")
        return self


class RewardRule(BaseModel):
    """A reward rule defining reward for an event."""

    event: RewardEvent
    reward: float = Field(ge=-100.0, le=100.0)


class GridworldSpec(BaseModel):
    """Complete specification for a gridworld environment.

    This is the main schema that the LLM must produce. All fields have
    defaults or constraints to minimize invalid generations.
    """

    # Metadata
    name: str = Field(
        max_length=50,
        pattern=r"^[a-z][a-z0-9_]*$",
        description="Unique environment name (lowercase, underscores)",
    )
    description: str = Field(
        max_length=200, description="Brief description of the environment"
    )

    # Grid configuration
    width: int = Field(ge=5, le=30, description="Grid width")
    height: int = Field(ge=5, le=30, description="Grid height")

    # Agent configuration
    agent_start: Position = Field(description="Agent starting position")

    # Entities (walls, goals, keys, doors, hazards, obstacles)
    entities: list[Entity] = Field(
        default_factory=list, max_length=200, description="List of entities on the grid"
    )

    # Observation type
    observation_type: ObservationType = Field(default=ObservationType.FULL_GRID)
    egocentric_radius: int = Field(
        default=3, ge=1, le=5, description="Radius for egocentric view"
    )

    # Reward configuration
    rewards: list[RewardRule] = Field(
        default_factory=lambda: [
            RewardRule(event=RewardEvent.REACH_GOAL, reward=1.0),
            RewardRule(event=RewardEvent.STEP_PENALTY, reward=-0.01),
        ],
        description="Reward rules",
    )

    # Termination conditions
    termination: list[TerminationCondition] = Field(
        default_factory=lambda: [
            TerminationCondition.REACH_GOAL,
            TerminationCondition.MAX_STEPS,
        ],
        description="Conditions that end the episode",
    )

    # Episode settings
    max_steps: int = Field(default=100, ge=10, le=500, description="Max steps per episode")

    # Whether keys are required to open doors
    keys_required: bool = Field(
        default=True, description="Whether keys are needed to open matching doors"
    )

    @field_validator("entities")
    @classmethod
    def validate_entities(cls, v: list[Entity]) -> list[Entity]:
        """Ensure at least one goal exists."""
        goal_count = sum(1 for e in v if e.type == EntityType.GOAL)
        if goal_count == 0:
            raise ValueError("At least one goal entity is required")
        return v

    @model_validator(mode="after")
    def validate_positions(self) -> "GridworldSpec":
        """Ensure all positions are within grid bounds."""
        # Check agent start
        if self.agent_start.x >= self.width or self.agent_start.y >= self.height:
            raise ValueError(
                f"Agent start position ({self.agent_start.x}, {self.agent_start.y}) "
                f"is outside grid bounds ({self.width}x{self.height})"
            )

        # Check entity positions
        for i, entity in enumerate(self.entities):
            if entity.position.x >= self.width or entity.position.y >= self.height:
                raise ValueError(
                    f"Entity {i} position ({entity.position.x}, {entity.position.y}) "
                    f"is outside grid bounds ({self.width}x{self.height})"
                )

            # Check patrol paths for moving obstacles
            if entity.patrol_path:
                for j, pos in enumerate(entity.patrol_path):
                    if pos.x >= self.width or pos.y >= self.height:
                        raise ValueError(
                            f"Entity {i} patrol path position {j} is outside grid bounds"
                        )

        # Check for entity at agent start
        agent_pos = (self.agent_start.x, self.agent_start.y)
        for entity in self.entities:
            if (entity.position.x, entity.position.y) == agent_pos:
                if entity.type == EntityType.WALL:
                    raise ValueError("Agent cannot start on a wall")

        return self

    @model_validator(mode="after")
    def validate_key_door_pairing(self) -> "GridworldSpec":
        """Ensure keys and doors have matching colors."""
        if not self.keys_required:
            return self

        key_colors = {e.color for e in self.entities if e.type == EntityType.KEY and e.color}
        door_colors = {e.color for e in self.entities if e.type == EntityType.DOOR and e.color}

        # Doors without matching keys
        unmatched_doors = door_colors - key_colors
        if unmatched_doors:
            raise ValueError(f"Doors with colors {unmatched_doors} have no matching keys")

        return self

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict) -> "GridworldSpec":
        """Create from dictionary."""
        return cls.model_validate(data)


# Simple example spec for testing and few-shot prompting
EXAMPLE_SPEC = GridworldSpec(
    name="simple_maze",
    description="A simple maze with walls and a goal",
    width=7,
    height=7,
    agent_start=Position(x=1, y=1),
    entities=[
        Entity(type=EntityType.GOAL, position=Position(x=5, y=5)),
        Entity(type=EntityType.WALL, position=Position(x=2, y=0)),
        Entity(type=EntityType.WALL, position=Position(x=2, y=1)),
        Entity(type=EntityType.WALL, position=Position(x=2, y=2)),
        Entity(type=EntityType.WALL, position=Position(x=4, y=4)),
        Entity(type=EntityType.WALL, position=Position(x=4, y=5)),
        Entity(type=EntityType.WALL, position=Position(x=4, y=6)),
    ],
    observation_type=ObservationType.FULL_GRID,
    rewards=[
        RewardRule(event=RewardEvent.REACH_GOAL, reward=1.0),
        RewardRule(event=RewardEvent.STEP_PENALTY, reward=-0.01),
    ],
    termination=[TerminationCondition.REACH_GOAL, TerminationCondition.MAX_STEPS],
    max_steps=100,
)

# Key-door example
KEY_DOOR_SPEC = GridworldSpec(
    name="key_door_puzzle",
    description="Collect the key to open the door and reach the goal",
    width=8,
    height=8,
    agent_start=Position(x=1, y=1),
    entities=[
        Entity(type=EntityType.GOAL, position=Position(x=6, y=6)),
        Entity(type=EntityType.KEY, position=Position(x=2, y=5), color="red"),
        Entity(type=EntityType.DOOR, position=Position(x=5, y=3), color="red"),
        # Walls creating a barrier
        Entity(type=EntityType.WALL, position=Position(x=4, y=0)),
        Entity(type=EntityType.WALL, position=Position(x=4, y=1)),
        Entity(type=EntityType.WALL, position=Position(x=4, y=2)),
        Entity(type=EntityType.WALL, position=Position(x=4, y=3)),
        Entity(type=EntityType.WALL, position=Position(x=4, y=4)),
        Entity(type=EntityType.WALL, position=Position(x=4, y=5)),
    ],
    observation_type=ObservationType.FULL_GRID,
    rewards=[
        RewardRule(event=RewardEvent.REACH_GOAL, reward=1.0),
        RewardRule(event=RewardEvent.COLLECT_KEY, reward=0.1),
        RewardRule(event=RewardEvent.OPEN_DOOR, reward=0.1),
        RewardRule(event=RewardEvent.STEP_PENALTY, reward=-0.01),
    ],
    termination=[TerminationCondition.REACH_GOAL, TerminationCondition.MAX_STEPS],
    max_steps=150,
    keys_required=True,
)


def get_schema_description() -> str:
    """Get a human-readable description of the schema for prompts."""
    return """
GRIDWORLD ENVIRONMENT SPECIFICATION SCHEMA

Required fields:
- name: string (lowercase with underscores, e.g., "maze_level_1")
- description: string (max 200 chars)
- width: integer (5-30)
- height: integer (5-30)
- agent_start: {x: int, y: int} (must be within grid)
- entities: list of entities (must include at least one goal)

Entity types:
- "wall": Impassable barrier
- "goal": Target location (episode ends on reach)
- "key": Collectible item (has "color": "red"|"blue"|"green"|"yellow")
- "door": Blocks passage until opened with matching key (has "color")
- "hazard": Dangerous tile (can end episode)
- "moving_obstacle": Moving hazard (has "movement": "horizontal"|"vertical"|"patrol"|"random")

Entity format:
{
  "type": "wall"|"goal"|"key"|"door"|"hazard"|"moving_obstacle",
  "position": {"x": int, "y": int},
  "color": "red"|"blue"|"green"|"yellow" (for keys/doors only),
  "movement": "horizontal"|"vertical"|"patrol"|"random" (for moving_obstacle only),
  "patrol_path": [{"x": int, "y": int}, ...] (for patrol movement only)
}

Optional fields:
- observation_type: "full_grid" (default) | "egocentric"
- egocentric_radius: integer 1-5 (default 3, only if egocentric)
- rewards: list of {event, reward} rules
- termination: list of termination conditions
- max_steps: integer 10-500 (default 100)
- keys_required: boolean (default true)

Reward events:
- "reach_goal": Agent reaches goal position
- "collect_key": Agent picks up a key
- "open_door": Agent opens a door
- "hit_hazard": Agent steps on hazard
- "hit_obstacle": Agent hit by moving obstacle
- "step_penalty": Applied every step
- "wall_bump": Agent tries to walk into wall

Termination conditions:
- "reach_goal": Episode ends when goal reached (success)
- "hit_hazard": Episode ends when hazard touched (failure)
- "hit_obstacle": Episode ends when hit by obstacle (failure)
- "max_steps": Episode ends when max_steps reached

COORDINATE SYSTEM:
- Origin (0,0) is top-left
- x increases to the right (columns)
- y increases downward (rows)
- All positions must satisfy: 0 <= x < width, 0 <= y < height
"""


def get_example_json() -> str:
    """Get example JSON for few-shot prompting."""
    import json

    return json.dumps(EXAMPLE_SPEC.to_dict(), indent=2)


def get_key_door_example_json() -> str:
    """Get key-door example JSON for few-shot prompting."""
    import json

    return json.dumps(KEY_DOOR_SPEC.to_dict(), indent=2)
