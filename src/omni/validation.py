"""Validation module for environment specs and compiled environments.

Provides three levels of validation:
1. Static checks - Schema validation, bounds checking
2. Smoke tests - Runtime behavior verification
3. Performance tests - Step timing checks
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from omni.compiler import GridworldEnv, compile_from_dict
from omni.config import get_config
from omni.spec_schema import GridworldSpec


@dataclass
class ValidationResult:
    """Result of a validation check."""

    passed: bool
    issues: list[str] = field(default_factory=list)
    traces: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.passed

    def add_issue(self, issue: str) -> None:
        """Add an issue to the result."""
        self.issues.append(issue)
        self.passed = False

    def merge(self, other: "ValidationResult") -> None:
        """Merge another result into this one."""
        if not other.passed:
            self.passed = False
        self.issues.extend(other.issues)
        self.traces.extend(other.traces)
        self.stats.update(other.stats)


def static_check(spec_or_json: dict | str) -> ValidationResult:
    """Perform static validation on a spec.

    Checks:
    - JSON parsability (if string)
    - Schema conformance
    - Bounds validation
    - Goal reachability (basic check)

    Args:
        spec_or_json: Either a dict spec or JSON string.

    Returns:
        ValidationResult with pass/fail and issues.
    """
    result = ValidationResult(passed=True)
    config = get_config()

    # Parse JSON if needed
    if isinstance(spec_or_json, str):
        try:
            spec_dict = json.loads(spec_or_json)
        except json.JSONDecodeError as e:
            result.add_issue(f"Invalid JSON: {e}")
            return result
    else:
        spec_dict = spec_or_json

    # Validate against schema
    try:
        spec = GridworldSpec.from_dict(spec_dict)
    except Exception as e:
        result.add_issue(f"Schema validation failed: {e}")
        return result

    # Check grid size bounds
    if spec.width > config.max_grid_size or spec.height > config.max_grid_size:
        result.add_issue(
            f"Grid size ({spec.width}x{spec.height}) exceeds max ({config.max_grid_size})"
        )

    if spec.width < config.min_grid_size or spec.height < config.min_grid_size:
        result.add_issue(
            f"Grid size ({spec.width}x{spec.height}) below min ({config.min_grid_size})"
        )

    # Check entity count
    if len(spec.entities) > config.max_entities:
        result.add_issue(
            f"Entity count ({len(spec.entities)}) exceeds max ({config.max_entities})"
        )

    # Check max steps
    if spec.max_steps > config.max_episode_steps:
        result.add_issue(
            f"Max steps ({spec.max_steps}) exceeds limit ({config.max_episode_steps})"
        )

    # Basic reachability check - ensure goal is not completely walled off
    # This is a simple heuristic, not a full pathfinding check
    result_reach = _check_basic_reachability(spec)
    result.merge(result_reach)

    result.stats["width"] = spec.width
    result.stats["height"] = spec.height
    result.stats["entity_count"] = len(spec.entities)
    result.stats["max_steps"] = spec.max_steps

    return result


def _check_basic_reachability(spec: GridworldSpec) -> ValidationResult:
    """Check goal reachability using BFS from agent start.

    For small grids this runs a full BFS to verify the agent can actually
    reach at least one goal (ignoring doors — keys might open them).  For
    very large grids (>900 cells) the BFS is still fast enough because we
    only traverse walkable tiles.
    """
    result = ValidationResult(passed=True)

    from collections import deque
    from omni.spec_schema import EntityType

    wall_positions: set[tuple[int, int]] = set()
    goal_positions: list[tuple[int, int]] = []
    door_positions: set[tuple[int, int]] = set()

    for entity in spec.entities:
        pos = (entity.position.x, entity.position.y)
        if entity.type == EntityType.WALL:
            wall_positions.add(pos)
        elif entity.type == EntityType.GOAL:
            goal_positions.append(pos)
        elif entity.type == EntityType.DOOR:
            door_positions.add(pos)

    if not goal_positions:
        result.add_issue("No goal entities found")
        return result

    agent_start = (spec.agent_start.x, spec.agent_start.y)

    # BFS treating walls as impassable, doors as passable (keys might be collected)
    visited: set[tuple[int, int]] = set()
    queue: deque[tuple[int, int]] = deque()
    queue.append(agent_start)
    visited.add(agent_start)

    goals_reachable: set[tuple[int, int]] = set()

    while queue:
        cx, cy = queue.popleft()

        if (cx, cy) in goal_positions:
            goals_reachable.add((cx, cy))

        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nx, ny = cx + dx, cy + dy
            if (
                0 <= nx < spec.width
                and 0 <= ny < spec.height
                and (nx, ny) not in visited
                and (nx, ny) not in wall_positions
            ):
                visited.add((nx, ny))
                queue.append((nx, ny))

    # Check results
    for goal in goal_positions:
        if goal not in goals_reachable:
            result.add_issue(
                f"Goal at {goal} is NOT reachable from agent start {agent_start} "
                f"(BFS found {len(visited)} reachable tiles out of "
                f"{spec.width * spec.height - len(wall_positions)} walkable tiles)"
            )

    # Check agent is not completely boxed in (no reachable tiles beyond start)
    if len(visited) <= 1 and agent_start not in goal_positions:
        result.add_issue(
            "Agent start position appears completely surrounded by walls "
            "(only 1 reachable tile)"
        )

    return result


def smoke_test(
    env: GridworldEnv,
    num_seeds: int | None = None,
    num_steps: int | None = None,
) -> ValidationResult:
    """Run smoke tests on a compiled environment.

    Checks:
    - reset() works without error
    - step() works without error
    - Observations have consistent shape
    - Rewards are finite (not NaN/inf)
    - done is boolean
    - Episode can terminate within max steps

    Args:
        env: The compiled environment.
        num_seeds: Number of seeds to test (default from config).
        num_steps: Steps per seed (default from config).

    Returns:
        ValidationResult with pass/fail and traces.
    """
    config = get_config()
    num_seeds = num_seeds or config.smoke_test_seeds
    num_steps = num_steps or config.smoke_test_steps

    result = ValidationResult(passed=True)
    traces: list[dict[str, Any]] = []
    terminated_count = 0

    for seed in range(num_seeds):
        trace: dict[str, Any] = {"seed": seed, "steps": [], "error": None}

        try:
            # Test reset
            obs, info = env.reset(seed=seed)
            trace["initial_obs_shape"] = obs.shape

            # Verify observation shape
            expected_shape = env.observation_space.shape
            if obs.shape != expected_shape:
                result.add_issue(
                    f"Seed {seed}: Observation shape {obs.shape} != expected {expected_shape}"
                )

            # Run steps with random actions
            episode_terminated = False
            for step_i in range(num_steps):
                action = env.action_space.sample()

                try:
                    obs, reward, terminated, truncated, info = env.step(action)
                except Exception as e:
                    result.add_issue(f"Seed {seed}, step {step_i}: step() raised {e}")
                    trace["error"] = str(e)
                    break

                # Check observation shape consistency
                if obs.shape != expected_shape:
                    result.add_issue(
                        f"Seed {seed}, step {step_i}: Obs shape changed to {obs.shape}"
                    )

                # Check reward is finite
                if not math.isfinite(reward):
                    result.add_issue(
                        f"Seed {seed}, step {step_i}: Non-finite reward: {reward}"
                    )

                # Check terminated/truncated are boolean
                if not isinstance(terminated, (bool, np.bool_)):
                    result.add_issue(
                        f"Seed {seed}, step {step_i}: terminated is not bool: {type(terminated)}"
                    )
                if not isinstance(truncated, (bool, np.bool_)):
                    result.add_issue(
                        f"Seed {seed}, step {step_i}: truncated is not bool: {type(truncated)}"
                    )

                trace["steps"].append(
                    {
                        "action": int(action),
                        "reward": float(reward),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                    }
                )

                if terminated or truncated:
                    episode_terminated = True
                    break

            if episode_terminated:
                terminated_count += 1

            trace["total_steps"] = len(trace["steps"])
            trace["episode_terminated"] = episode_terminated

        except Exception as e:
            result.add_issue(f"Seed {seed}: Unexpected error: {e}")
            trace["error"] = str(e)

        traces.append(trace)

    # Check that at least one episode terminated (environment is solvable/terminable)
    if terminated_count == 0:
        result.add_issue(
            f"No episodes terminated in {num_seeds} seeds x {num_steps} steps. "
            "Environment may be unsolvable or have very long episodes."
        )

    result.traces = traces
    result.stats["seeds_tested"] = num_seeds
    result.stats["steps_per_seed"] = num_steps
    result.stats["terminated_count"] = terminated_count

    return result


def perf_test(
    env: GridworldEnv,
    num_steps: int | None = None,
    max_step_time_ms: float | None = None,
) -> ValidationResult:
    """Test environment performance.

    Args:
        env: The compiled environment.
        num_steps: Number of steps to time (default from config).
        max_step_time_ms: Max allowed average step time in ms (default from config).

    Returns:
        ValidationResult with timing stats.
    """
    config = get_config()
    num_steps = num_steps or config.perf_test_steps
    max_step_time_ms = max_step_time_ms or config.max_step_time_ms

    result = ValidationResult(passed=True)

    try:
        env.reset(seed=42)

        step_times: list[float] = []
        for _ in range(num_steps):
            action = env.action_space.sample()

            start = time.perf_counter()
            obs, reward, terminated, truncated, info = env.step(action)
            elapsed = time.perf_counter() - start

            step_times.append(elapsed * 1000)  # Convert to ms

            if terminated or truncated:
                env.reset()

        avg_step_time = sum(step_times) / len(step_times)
        max_step_time = max(step_times)
        min_step_time = min(step_times)

        result.stats["avg_step_time_ms"] = avg_step_time
        result.stats["max_step_time_ms"] = max_step_time
        result.stats["min_step_time_ms"] = min_step_time
        result.stats["steps_measured"] = num_steps

        if avg_step_time > max_step_time_ms:
            result.add_issue(
                f"Average step time ({avg_step_time:.3f}ms) exceeds limit ({max_step_time_ms}ms)"
            )

    except Exception as e:
        result.add_issue(f"Performance test error: {e}")

    return result


def validate_spec(spec_or_json: dict | str) -> ValidationResult:
    """Full validation pipeline for a spec.

    Runs static checks, compiles the environment, then runs smoke and perf tests.

    Args:
        spec_or_json: Either a dict spec or JSON string.

    Returns:
        Combined ValidationResult.
    """
    result = ValidationResult(passed=True)

    # Static checks
    static_result = static_check(spec_or_json)
    result.merge(static_result)

    if not result.passed:
        return result

    # Parse spec
    if isinstance(spec_or_json, str):
        spec_dict = json.loads(spec_or_json)
    else:
        spec_dict = spec_or_json

    # Compile environment
    try:
        env = compile_from_dict(spec_dict)
    except Exception as e:
        result.add_issue(f"Compilation failed: {e}")
        return result

    # Smoke test
    smoke_result = smoke_test(env)
    result.merge(smoke_result)

    if not result.passed:
        return result

    # Performance test
    perf_result = perf_test(env)
    result.merge(perf_result)

    return result


def format_validation_result(result: ValidationResult) -> str:
    """Format a validation result as a human-readable string."""
    lines = []

    if result.passed:
        lines.append("PASSED")
    else:
        lines.append("FAILED")
        lines.append("")
        lines.append("Issues:")
        for issue in result.issues:
            lines.append(f"  - {issue}")

    if result.stats:
        lines.append("")
        lines.append("Stats:")
        for key, value in result.stats.items():
            if isinstance(value, float):
                lines.append(f"  {key}: {value:.4f}")
            else:
                lines.append(f"  {key}: {value}")

    return "\n".join(lines)
