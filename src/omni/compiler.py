"""Compiler that converts GridworldSpec JSON into a Gymnasium environment.

This is the core of the safe execution model - we never execute arbitrary code,
only interpret a constrained JSON spec into a fixed environment template.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from omni.spec_schema import (
    EntityType,
    GridworldSpec,
    MovementPattern,
    ObservationType,
    RewardEvent,
    TerminationCondition,
)


# Cell type encoding for observations
CELL_EMPTY = 0
CELL_WALL = 1
CELL_GOAL = 2
CELL_KEY_RED = 3
CELL_KEY_BLUE = 4
CELL_KEY_GREEN = 5
CELL_KEY_YELLOW = 6
CELL_DOOR_RED = 7
CELL_DOOR_BLUE = 8
CELL_DOOR_GREEN = 9
CELL_DOOR_YELLOW = 10
CELL_HAZARD = 11
CELL_OBSTACLE = 12
CELL_AGENT = 13

COLOR_TO_KEY_CELL = {
    "red": CELL_KEY_RED,
    "blue": CELL_KEY_BLUE,
    "green": CELL_KEY_GREEN,
    "yellow": CELL_KEY_YELLOW,
}

COLOR_TO_DOOR_CELL = {
    "red": CELL_DOOR_RED,
    "blue": CELL_DOOR_BLUE,
    "green": CELL_DOOR_GREEN,
    "yellow": CELL_DOOR_YELLOW,
}

# Actions
ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
ACTION_INTERACT = 4  # For future use (currently automatic)

NUM_ACTIONS = 4  # Only movement for MVP


class GridworldEnv(gym.Env):
    """A gridworld environment compiled from a GridworldSpec."""

    metadata = {"render_modes": ["ansi", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        spec: GridworldSpec,
        render_mode: str | None = None,
        seed: int | None = None,
    ):
        """Initialize the environment from a spec.

        Args:
            spec: The GridworldSpec defining the environment.
            render_mode: How to render ('ansi' for text, 'rgb_array' for image).
            seed: Random seed for reproducibility.
        """
        super().__init__()
        self.spec_data = spec
        self.render_mode = render_mode
        self._seed = seed

        # Grid dimensions
        self.width = spec.width
        self.height = spec.height

        # Initialize state tracking
        self._agent_pos: np.ndarray = np.array([0, 0])
        self._collected_keys: set[str] = set()
        self._opened_doors: set[tuple[int, int]] = set()
        self._current_step: int = 0

        # Build static grid and entity lists
        self._build_from_spec(spec)

        # Build reward lookup
        self._reward_map: dict[RewardEvent, float] = {}
        for rule in spec.rewards:
            self._reward_map[rule.event] = rule.reward

        # Build termination set
        self._termination_conditions: set[TerminationCondition] = set(spec.termination)

        # Define action and observation spaces
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        if spec.observation_type == ObservationType.FULL_GRID:
            # Full grid observation: (height, width) with cell type encoding
            self.observation_space = spaces.Box(
                low=0,
                high=CELL_AGENT,
                shape=(self.height, self.width),
                dtype=np.int32,
            )
        else:
            # Egocentric observation: (2*radius+1, 2*radius+1)
            radius = spec.egocentric_radius
            obs_size = 2 * radius + 1
            self.observation_space = spaces.Box(
                low=0,
                high=CELL_AGENT,
                shape=(obs_size, obs_size),
                dtype=np.int32,
            )

        # Moving obstacle state
        self._obstacle_positions: dict[int, tuple[int, int]] = {}
        self._obstacle_directions: dict[int, int] = {}  # 1 or -1
        self._obstacle_patrol_indices: dict[int, int] = {}

    def _build_from_spec(self, spec: GridworldSpec) -> None:
        """Build internal data structures from spec."""
        # Static grid for walls (immutable during episode)
        self._static_grid = np.zeros((self.height, self.width), dtype=np.int32)

        # Entity positions by type
        self._goals: list[tuple[int, int]] = []
        self._keys: dict[tuple[int, int], str] = {}  # pos -> color
        self._doors: dict[tuple[int, int], str] = {}  # pos -> color
        self._hazards: set[tuple[int, int]] = set()
        self._obstacles: list[dict] = []  # Moving obstacle configs

        # Agent start position
        self._agent_start = np.array([spec.agent_start.x, spec.agent_start.y])

        # Process entities
        for i, entity in enumerate(spec.entities):
            pos = (entity.position.x, entity.position.y)

            if entity.type == EntityType.WALL:
                self._static_grid[pos[1], pos[0]] = CELL_WALL

            elif entity.type == EntityType.GOAL:
                self._goals.append(pos)

            elif entity.type == EntityType.KEY:
                color = entity.color or "red"
                self._keys[pos] = color

            elif entity.type == EntityType.DOOR:
                color = entity.color or "red"
                self._doors[pos] = color

            elif entity.type == EntityType.HAZARD:
                self._hazards.add(pos)

            elif entity.type == EntityType.MOVING_OBSTACLE:
                obstacle_config = {
                    "id": i,
                    "start_pos": pos,
                    "movement": entity.movement or MovementPattern.HORIZONTAL,
                    "patrol_path": (
                        [(p.x, p.y) for p in entity.patrol_path]
                        if entity.patrol_path
                        else None
                    ),
                }
                self._obstacles.append(obstacle_config)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Reset the environment to initial state.

        Args:
            seed: Random seed.
            options: Additional options (unused).

        Returns:
            Tuple of (observation, info dict).
        """
        super().reset(seed=seed or self._seed)

        # Reset agent position
        self._agent_pos = self._agent_start.copy()

        # Reset collected keys and opened doors
        self._collected_keys = set()
        self._opened_doors = set()

        # Reset step counter
        self._current_step = 0

        # Reset moving obstacles
        self._obstacle_positions = {}
        self._obstacle_directions = {}
        self._obstacle_patrol_indices = {}

        for obs_config in self._obstacles:
            obs_id = obs_config["id"]
            self._obstacle_positions[obs_id] = obs_config["start_pos"]
            self._obstacle_directions[obs_id] = 1  # Start moving positive direction
            self._obstacle_patrol_indices[obs_id] = 0

        return self._get_observation(), self._get_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one environment step.

        Args:
            action: The action to take (0=up, 1=down, 2=left, 3=right).

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        self._current_step += 1
        reward = 0.0
        terminated = False
        truncated = False

        # Calculate new position based on action
        new_pos = self._agent_pos.copy()
        if action == ACTION_UP:
            new_pos[1] -= 1
        elif action == ACTION_DOWN:
            new_pos[1] += 1
        elif action == ACTION_LEFT:
            new_pos[0] -= 1
        elif action == ACTION_RIGHT:
            new_pos[0] += 1

        # Check bounds
        if 0 <= new_pos[0] < self.width and 0 <= new_pos[1] < self.height:
            new_pos_tuple = (int(new_pos[0]), int(new_pos[1]))

            # Check for wall collision
            if self._static_grid[new_pos[1], new_pos[0]] == CELL_WALL:
                reward += self._reward_map.get(RewardEvent.WALL_BUMP, 0.0)
            # Check for door (need key to pass)
            elif new_pos_tuple in self._doors and new_pos_tuple not in self._opened_doors:
                door_color = self._doors[new_pos_tuple]
                if self.spec_data.keys_required and door_color not in self._collected_keys:
                    # Can't pass, treat like wall
                    reward += self._reward_map.get(RewardEvent.WALL_BUMP, 0.0)
                else:
                    # Open door and pass through
                    self._opened_doors.add(new_pos_tuple)
                    self._agent_pos = new_pos
                    reward += self._reward_map.get(RewardEvent.OPEN_DOOR, 0.0)
            else:
                # Valid move
                self._agent_pos = new_pos
        else:
            # Out of bounds, treat like wall bump
            reward += self._reward_map.get(RewardEvent.WALL_BUMP, 0.0)

        # Check for key collection
        agent_pos_tuple = (int(self._agent_pos[0]), int(self._agent_pos[1]))
        if agent_pos_tuple in self._keys:
            key_color = self._keys[agent_pos_tuple]
            if key_color not in self._collected_keys:
                self._collected_keys.add(key_color)
                reward += self._reward_map.get(RewardEvent.COLLECT_KEY, 0.0)

        # Check for goal reached
        if agent_pos_tuple in self._goals:
            reward += self._reward_map.get(RewardEvent.REACH_GOAL, 0.0)
            if TerminationCondition.REACH_GOAL in self._termination_conditions:
                terminated = True

        # Check for hazard
        if agent_pos_tuple in self._hazards:
            reward += self._reward_map.get(RewardEvent.HIT_HAZARD, 0.0)
            if TerminationCondition.HIT_HAZARD in self._termination_conditions:
                terminated = True

        # Move obstacles and check collision
        self._update_obstacles()
        for obs_id, obs_pos in self._obstacle_positions.items():
            if obs_pos == agent_pos_tuple:
                reward += self._reward_map.get(RewardEvent.HIT_OBSTACLE, 0.0)
                if TerminationCondition.HIT_OBSTACLE in self._termination_conditions:
                    terminated = True

        # Step penalty
        reward += self._reward_map.get(RewardEvent.STEP_PENALTY, 0.0)

        # Check max steps (truncation, not termination)
        if self._current_step >= self.spec_data.max_steps:
            if TerminationCondition.MAX_STEPS in self._termination_conditions:
                truncated = True

        return self._get_observation(), reward, terminated, truncated, self._get_info()

    def _update_obstacles(self) -> None:
        """Update positions of moving obstacles."""
        for obs_config in self._obstacles:
            obs_id = obs_config["id"]
            current_pos = self._obstacle_positions[obs_id]
            movement = obs_config["movement"]

            if movement == MovementPattern.HORIZONTAL:
                direction = self._obstacle_directions[obs_id]
                new_x = current_pos[0] + direction
                if new_x < 0 or new_x >= self.width or self._static_grid[current_pos[1], new_x] == CELL_WALL:
                    direction *= -1
                    self._obstacle_directions[obs_id] = direction
                    new_x = current_pos[0] + direction
                if 0 <= new_x < self.width and self._static_grid[current_pos[1], new_x] != CELL_WALL:
                    self._obstacle_positions[obs_id] = (new_x, current_pos[1])

            elif movement == MovementPattern.VERTICAL:
                direction = self._obstacle_directions[obs_id]
                new_y = current_pos[1] + direction
                if new_y < 0 or new_y >= self.height or self._static_grid[new_y, current_pos[0]] == CELL_WALL:
                    direction *= -1
                    self._obstacle_directions[obs_id] = direction
                    new_y = current_pos[1] + direction
                if 0 <= new_y < self.height and self._static_grid[new_y, current_pos[0]] != CELL_WALL:
                    self._obstacle_positions[obs_id] = (current_pos[0], new_y)

            elif movement == MovementPattern.PATROL:
                patrol_path = obs_config["patrol_path"]
                if patrol_path:
                    idx = self._obstacle_patrol_indices[obs_id]
                    idx = (idx + 1) % len(patrol_path)
                    self._obstacle_patrol_indices[obs_id] = idx
                    self._obstacle_positions[obs_id] = patrol_path[idx]

            elif movement == MovementPattern.RANDOM:
                # Random movement
                directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
                self.np_random.shuffle(directions)
                for dx, dy in directions:
                    new_x, new_y = current_pos[0] + dx, current_pos[1] + dy
                    if (
                        0 <= new_x < self.width
                        and 0 <= new_y < self.height
                        and self._static_grid[new_y, new_x] != CELL_WALL
                    ):
                        self._obstacle_positions[obs_id] = (new_x, new_y)
                        break

    def _get_observation(self) -> np.ndarray:
        """Get the current observation."""
        if self.spec_data.observation_type == ObservationType.FULL_GRID:
            return self._get_full_grid_observation()
        else:
            return self._get_egocentric_observation()

    def _get_full_grid_observation(self) -> np.ndarray:
        """Get full grid observation."""
        obs = self._static_grid.copy()

        # Add goals
        for pos in self._goals:
            obs[pos[1], pos[0]] = CELL_GOAL

        # Add keys (only uncollected)
        for pos, color in self._keys.items():
            if color not in self._collected_keys:
                obs[pos[1], pos[0]] = COLOR_TO_KEY_CELL.get(color, CELL_KEY_RED)

        # Add doors (only unopened)
        for pos, color in self._doors.items():
            if pos not in self._opened_doors:
                obs[pos[1], pos[0]] = COLOR_TO_DOOR_CELL.get(color, CELL_DOOR_RED)

        # Add hazards
        for pos in self._hazards:
            obs[pos[1], pos[0]] = CELL_HAZARD

        # Add moving obstacles
        for obs_pos in self._obstacle_positions.values():
            obs[obs_pos[1], obs_pos[0]] = CELL_OBSTACLE

        # Add agent
        obs[int(self._agent_pos[1]), int(self._agent_pos[0])] = CELL_AGENT

        return obs

    def _get_egocentric_observation(self) -> np.ndarray:
        """Get egocentric (local) observation around agent."""
        radius = self.spec_data.egocentric_radius
        obs_size = 2 * radius + 1

        # Get full grid first
        full_obs = self._get_full_grid_observation()

        # Create padded version (walls outside bounds)
        padded = np.full(
            (self.height + 2 * radius, self.width + 2 * radius),
            CELL_WALL,
            dtype=np.int32,
        )
        padded[radius : radius + self.height, radius : radius + self.width] = full_obs

        # Extract local patch
        agent_x, agent_y = int(self._agent_pos[0]), int(self._agent_pos[1])
        local_obs = padded[
            agent_y : agent_y + obs_size, agent_x : agent_x + obs_size
        ].copy()

        return local_obs

    def _get_info(self) -> dict:
        """Get info dict."""
        return {
            "agent_pos": (int(self._agent_pos[0]), int(self._agent_pos[1])),
            "collected_keys": list(self._collected_keys),
            "opened_doors": list(self._opened_doors),
            "step": self._current_step,
        }

    def render(self) -> str | np.ndarray | None:
        """Render the environment."""
        if self.render_mode == "ansi":
            return self._render_ansi()
        elif self.render_mode == "rgb_array":
            return self._render_rgb()
        return None

    def _render_ansi(self) -> str:
        """Render as ASCII text."""
        cell_chars = {
            CELL_EMPTY: ".",
            CELL_WALL: "#",
            CELL_GOAL: "G",
            CELL_KEY_RED: "r",
            CELL_KEY_BLUE: "b",
            CELL_KEY_GREEN: "g",
            CELL_KEY_YELLOW: "y",
            CELL_DOOR_RED: "R",
            CELL_DOOR_BLUE: "B",
            CELL_DOOR_GREEN: "G",
            CELL_DOOR_YELLOW: "Y",
            CELL_HAZARD: "X",
            CELL_OBSTACLE: "O",
            CELL_AGENT: "A",
        }

        obs = self._get_full_grid_observation()
        lines = []
        for row in obs:
            line = "".join(cell_chars.get(cell, "?") for cell in row)
            lines.append(line)
        return "\n".join(lines)

    def _render_rgb(self) -> np.ndarray:
        """Render as RGB image."""
        cell_colors = {
            CELL_EMPTY: (255, 255, 255),
            CELL_WALL: (64, 64, 64),
            CELL_GOAL: (0, 255, 0),
            CELL_KEY_RED: (255, 100, 100),
            CELL_KEY_BLUE: (100, 100, 255),
            CELL_KEY_GREEN: (100, 255, 100),
            CELL_KEY_YELLOW: (255, 255, 100),
            CELL_DOOR_RED: (200, 0, 0),
            CELL_DOOR_BLUE: (0, 0, 200),
            CELL_DOOR_GREEN: (0, 200, 0),
            CELL_DOOR_YELLOW: (200, 200, 0),
            CELL_HAZARD: (255, 0, 0),
            CELL_OBSTACLE: (128, 0, 128),
            CELL_AGENT: (0, 0, 255),
        }

        obs = self._get_full_grid_observation()
        cell_size = 20
        img = np.zeros((self.height * cell_size, self.width * cell_size, 3), dtype=np.uint8)

        for y in range(self.height):
            for x in range(self.width):
                color = cell_colors.get(obs[y, x], (128, 128, 128))
                img[
                    y * cell_size : (y + 1) * cell_size,
                    x * cell_size : (x + 1) * cell_size,
                ] = color

        return img


def compile_spec(spec: GridworldSpec, seed: int | None = None) -> GridworldEnv:
    """Compile a GridworldSpec into a Gymnasium environment.

    Args:
        spec: The environment specification.
        seed: Optional random seed.

    Returns:
        A GridworldEnv instance.
    """
    return GridworldEnv(spec, seed=seed)


def compile_from_dict(spec_dict: dict, seed: int | None = None) -> GridworldEnv:
    """Compile an environment from a dictionary spec.

    Args:
        spec_dict: Dictionary containing the spec.
        seed: Optional random seed.

    Returns:
        A GridworldEnv instance.

    Raises:
        ValueError: If the spec is invalid.
    """
    spec = GridworldSpec.from_dict(spec_dict)
    return compile_spec(spec, seed=seed)


def compile_from_json(json_str: str, seed: int | None = None) -> GridworldEnv:
    """Compile an environment from a JSON string.

    Args:
        json_str: JSON string containing the spec.
        seed: Optional random seed.

    Returns:
        A GridworldEnv instance.

    Raises:
        ValueError: If the JSON is invalid or spec is invalid.
    """
    import json

    try:
        spec_dict = json.loads(json_str)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON: {e}") from e

    return compile_from_dict(spec_dict, seed=seed)
