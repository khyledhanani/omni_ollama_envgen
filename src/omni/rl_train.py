"""RL training and evaluation using tabular Q-learning.

Uses Q-learning for fast training on discrete gridworld environments.
This is much faster than deep RL for our small discrete environments.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from omni.compiler import GridworldEnv, compile_from_dict
from omni.config import get_config


def calculate_complexity(spec_dict: dict) -> float:
    """Calculate environment complexity score for scaling training budget.

    Complexity is based on:
    - Grid size (larger = more states to explore)
    - Number of keys/doors (combinatorial state explosion)
    - Hazards and moving obstacles (harder to learn)

    Returns:
        Complexity multiplier (1.0 = baseline, higher = more complex)
    """
    width = spec_dict.get("width", 5)
    height = spec_dict.get("height", 5)
    grid_size = width * height

    # Count entity types
    entities = spec_dict.get("entities", [])
    num_keys = sum(1 for e in entities if e.get("type") == "key")
    num_doors = sum(1 for e in entities if e.get("type") == "door")
    num_hazards = sum(1 for e in entities if e.get("type") == "hazard")
    num_moving = sum(1 for e in entities if e.get("type") == "moving_obstacle")

    # Base complexity from grid size (normalized to 5x5 = 1.0)
    grid_complexity = grid_size / 25.0

    # Keys create exponential state space (2^n key states)
    key_complexity = 2 ** num_keys if num_keys > 0 else 1.0

    # Doors, hazards, and moving obstacles add difficulty
    obstacle_complexity = 1.0 + (num_hazards * 0.5) + (num_moving * 1.0)

    # Combined complexity (capped at reasonable max)
    complexity = grid_complexity * key_complexity * obstacle_complexity
    return min(complexity, 20.0)  # Cap at 20x baseline


@dataclass
class TrainingMetrics:
    """Metrics from training and evaluation."""

    success_rate: float
    mean_reward: float
    mean_steps_to_goal: float
    training_time: float
    eval_episodes: int
    total_timesteps: int
    learning_progress: float  # Change in success rate from start to end

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "success_rate": self.success_rate,
            "mean_reward": self.mean_reward,
            "mean_steps_to_goal": self.mean_steps_to_goal,
            "training_time": self.training_time,
            "eval_episodes": self.eval_episodes,
            "total_timesteps": self.total_timesteps,
            "learning_progress": self.learning_progress,
        }


class QLearningAgent:
    """Tabular Q-learning agent for gridworld environments."""

    def __init__(
        self,
        n_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
    ):
        """Initialize the Q-learning agent.

        Args:
            n_actions: Number of actions.
            learning_rate: Learning rate (alpha).
            discount_factor: Discount factor (gamma).
            epsilon_start: Initial exploration rate.
            epsilon_end: Minimum exploration rate.
            epsilon_decay: Epsilon decay per episode.
        """
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Q-table: state_key -> action -> value
        self.q_table: dict[str, np.ndarray] = defaultdict(
            lambda: np.zeros(n_actions)
        )

    def _state_to_key(self, state: np.ndarray) -> str:
        """Convert state array to hashable key."""
        return state.tobytes()

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        """Select an action using epsilon-greedy policy.

        Args:
            state: Current state observation.
            greedy: If True, always select best action.

        Returns:
            Selected action.
        """
        if not greedy and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)

        key = self._state_to_key(state)
        return int(np.argmax(self.q_table[key]))

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Update Q-value for a transition.

        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            next_state: Next state.
            done: Whether episode ended.
        """
        key = self._state_to_key(state)
        next_key = self._state_to_key(next_state)

        # Q-learning update
        current_q = self.q_table[key][action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_key])

        self.q_table[key][action] = current_q + self.lr * (target - current_q)

    def decay_epsilon(self) -> None:
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)


def train_agent(
    env: GridworldEnv,
    timesteps: int,
    learning_rate: float | None = None,
    discount_factor: float | None = None,
    epsilon_start: float | None = None,
    epsilon_end: float | None = None,
    epsilon_decay: float | None = None,
    early_stop_check_interval: int = 5000,
    early_stop_success_threshold: float = 1.0,
    early_stop_eval_episodes: int = 10,
) -> tuple[QLearningAgent, int]:
    """Train a Q-learning agent on an environment.

    Args:
        env: The environment to train on.
        timesteps: Number of training timesteps.
        learning_rate: Learning rate.
        discount_factor: Discount factor.
        epsilon_start: Initial exploration rate.
        epsilon_end: Minimum exploration rate.
        epsilon_decay: Epsilon decay rate.
        early_stop_check_interval: Check for early stopping every N timesteps.
        early_stop_success_threshold: Stop if success rate reaches this value.
        early_stop_eval_episodes: Number of episodes for early stop evaluation.

    Returns:
        Tuple of (trained agent, actual timesteps used).
    """
    config = get_config()

    agent = QLearningAgent(
        n_actions=env.action_space.n,
        learning_rate=learning_rate or config.learning_rate,
        discount_factor=discount_factor or config.discount_factor,
        epsilon_start=epsilon_start or config.epsilon_start,
        epsilon_end=epsilon_end or config.epsilon_end,
        epsilon_decay=epsilon_decay or config.epsilon_decay,
    )

    step_count = 0
    episode_count = 0
    last_check = 0

    while step_count < timesteps:
        obs, _ = env.reset(seed=episode_count)
        done = False

        while not done and step_count < timesteps:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.update(obs, action, reward, next_obs, done)
            obs = next_obs
            step_count += 1

        agent.decay_epsilon()
        episode_count += 1

        # Check for early stopping periodically
        if step_count - last_check >= early_stop_check_interval:
            last_check = step_count
            # Quick eval to check success rate
            eval_metrics = evaluate_agent(
                env, agent, num_episodes=early_stop_eval_episodes, seed_offset=50000
            )
            if eval_metrics["success_rate"] >= early_stop_success_threshold:
                break

    return agent, step_count


def evaluate_agent(
    env: GridworldEnv,
    agent: QLearningAgent,
    num_episodes: int,
    seed_offset: int = 10000,
) -> dict[str, float]:
    """Evaluate a trained agent.

    Args:
        env: The environment to evaluate on.
        agent: The trained agent.
        num_episodes: Number of evaluation episodes.
        seed_offset: Seed offset for evaluation (to use different seeds than training).

    Returns:
        Dictionary with evaluation metrics.
    """
    rewards = []
    successes = []
    steps_to_goal = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            action = agent.select_action(obs, greedy=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1

        rewards.append(total_reward)

        # Check if goal was reached (terminated = True means goal reached or hazard hit)
        # We need to check if it was a success (positive reward episode typically)
        # A simple heuristic: if terminated (not truncated) and reward > 0, it's success
        is_success = terminated and total_reward > 0
        successes.append(1.0 if is_success else 0.0)

        if is_success:
            steps_to_goal.append(steps)

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "success_rate": float(np.mean(successes)),
        "mean_steps_to_goal": float(np.mean(steps_to_goal)) if steps_to_goal else float("inf"),
    }


def train_and_evaluate(
    spec_json: str,
    training_timesteps: int | None = None,
    eval_episodes: int | None = None,
    scale_by_complexity: bool = True,
    early_stop: bool = True,
) -> dict[str, Any]:
    """Train and evaluate an agent on a spec.

    This is the main entry point for the sandbox worker.

    Args:
        spec_json: JSON string of the environment spec.
        training_timesteps: Base number of training timesteps.
        eval_episodes: Number of evaluation episodes.
        scale_by_complexity: If True, scale timesteps based on env complexity.
        early_stop: If True, stop training when 100% success rate is reached.

    Returns:
        Dictionary with training metrics.
    """
    config = get_config()
    base_timesteps = training_timesteps or config.training_timesteps
    eval_episodes = eval_episodes or config.eval_episodes

    # Parse spec and create environment
    spec_dict = json.loads(spec_json)
    env = compile_from_dict(spec_dict)

    # Calculate complexity and scale training budget
    complexity = calculate_complexity(spec_dict)
    if scale_by_complexity:
        scaled_timesteps = int(base_timesteps * complexity)
        # Cap at reasonable maximum (10x base)
        scaled_timesteps = min(scaled_timesteps, base_timesteps * 10)
    else:
        scaled_timesteps = base_timesteps

    # Evaluate before training (baseline)
    random_agent = QLearningAgent(n_actions=env.action_space.n, epsilon_start=1.0, epsilon_end=1.0)
    pre_metrics = evaluate_agent(env, random_agent, num_episodes=eval_episodes // 3 or 10)
    pre_success = pre_metrics["success_rate"]

    # Train with early stopping
    start_time = time.time()
    agent, actual_timesteps = train_agent(
        env,
        timesteps=scaled_timesteps,
        early_stop_check_interval=max(5000, base_timesteps // 10),
        early_stop_success_threshold=1.0 if early_stop else float("inf"),
        early_stop_eval_episodes=10,
    )
    training_time = time.time() - start_time

    # Evaluate after training
    post_metrics = evaluate_agent(env, agent, num_episodes=eval_episodes)
    post_success = post_metrics["success_rate"]

    # Calculate learning progress
    learning_progress = post_success - pre_success

    return TrainingMetrics(
        success_rate=post_metrics["success_rate"],
        mean_reward=post_metrics["mean_reward"],
        mean_steps_to_goal=post_metrics["mean_steps_to_goal"],
        training_time=training_time,
        eval_episodes=eval_episodes,
        total_timesteps=actual_timesteps,
        learning_progress=learning_progress,
    ).to_dict()


def quick_evaluate(spec_json: str, num_episodes: int = 10) -> dict[str, Any]:
    """Quick evaluation with random policy (no training).

    Useful for sanity checking environments.

    Args:
        spec_json: JSON string of the environment spec.
        num_episodes: Number of episodes to run.

    Returns:
        Dictionary with evaluation metrics.
    """
    spec_dict = json.loads(spec_json)
    env = compile_from_dict(spec_dict)

    rewards = []
    lengths = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=ep)
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1

        rewards.append(total_reward)
        lengths.append(steps)

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_length": float(np.mean(lengths)),
        "std_length": float(np.std(lengths)),
    }
