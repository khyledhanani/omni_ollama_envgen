"""Sandbox execution for environment validation and training.

Since we use JSON DSL (not arbitrary code), the sandbox is simpler.
We run validation and training in subprocesses with timeouts for isolation.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import traceback
from dataclasses import dataclass
from typing import Any, Callable

from omni.config import get_config


@dataclass
class SandboxResult:
    """Result from sandbox execution."""

    success: bool
    result: Any = None
    error: str | None = None
    traceback: str | None = None
    timed_out: bool = False


def _run_in_process(
    func: Callable,
    args: tuple,
    kwargs: dict,
    result_queue: mp.Queue,
) -> None:
    """Worker function that runs in a subprocess."""
    try:
        result = func(*args, **kwargs)
        result_queue.put(SandboxResult(success=True, result=result))
    except Exception as e:
        result_queue.put(
            SandboxResult(
                success=False,
                error=str(e),
                traceback=traceback.format_exc(),
            )
        )


def run_sandboxed(
    func: Callable,
    args: tuple = (),
    kwargs: dict | None = None,
    timeout: int | None = None,
) -> SandboxResult:
    """Run a function in a sandboxed subprocess with timeout.

    Args:
        func: Function to run.
        args: Positional arguments.
        kwargs: Keyword arguments.
        timeout: Timeout in seconds (default from config).

    Returns:
        SandboxResult with success/failure and result or error.
    """
    config = get_config()
    timeout = timeout or config.sandbox_timeout
    kwargs = kwargs or {}

    # Create a queue for results
    result_queue = mp.Queue()

    # Create and start the process
    process = mp.Process(
        target=_run_in_process,
        args=(func, args, kwargs, result_queue),
    )
    process.start()

    # Wait for result with timeout
    process.join(timeout=timeout)

    if process.is_alive():
        # Timeout - kill the process
        process.terminate()
        process.join(timeout=5)  # Give it 5 seconds to terminate
        if process.is_alive():
            process.kill()
            process.join()

        return SandboxResult(
            success=False,
            error=f"Execution timed out after {timeout} seconds",
            timed_out=True,
        )

    # Get result from queue
    if result_queue.empty():
        return SandboxResult(
            success=False,
            error="Process completed but no result returned",
        )

    return result_queue.get()


def validate_spec_sandboxed(spec_json: str, timeout: int | None = None) -> SandboxResult:
    """Run spec validation in a sandbox.

    Args:
        spec_json: JSON string of the spec.
        timeout: Timeout in seconds.

    Returns:
        SandboxResult containing ValidationResult or error.
    """
    from omni.validation import validate_spec

    return run_sandboxed(
        _validate_spec_worker,
        args=(spec_json,),
        timeout=timeout,
    )


def _validate_spec_worker(spec_json: str) -> dict:
    """Worker function for validation (runs in subprocess)."""
    from omni.validation import validate_spec

    result = validate_spec(spec_json)
    # Convert to dict for pickling
    return {
        "passed": result.passed,
        "issues": result.issues,
        "stats": result.stats,
        "traces": result.traces,
    }


def train_env_sandboxed(
    spec_json: str,
    training_timesteps: int | None = None,
    eval_episodes: int | None = None,
    timeout: int | None = None,
) -> SandboxResult:
    """Run RL training in a sandbox.

    Args:
        spec_json: JSON string of the spec.
        training_timesteps: Number of training timesteps.
        eval_episodes: Number of evaluation episodes.
        timeout: Timeout in seconds.

    Returns:
        SandboxResult containing training metrics or error.
    """
    config = get_config()
    training_timesteps = training_timesteps or config.training_timesteps
    eval_episodes = eval_episodes or config.eval_episodes

    # Use longer timeout for training
    if timeout is None:
        # Estimate timeout: ~30 minutes max for training
        timeout = max(config.sandbox_timeout, 1800)

    return run_sandboxed(
        _train_env_worker,
        args=(spec_json, training_timesteps, eval_episodes),
        timeout=timeout,
    )


def _train_env_worker(
    spec_json: str,
    training_timesteps: int,
    eval_episodes: int,
) -> dict:
    """Worker function for training (runs in subprocess)."""
    from omni.rl_train import train_and_evaluate

    metrics = train_and_evaluate(
        spec_json=spec_json,
        training_timesteps=training_timesteps,
        eval_episodes=eval_episodes,
    )
    return metrics


class SandboxedValidator:
    """Validator that runs checks in sandboxed subprocesses."""

    def __init__(self, timeout: int | None = None):
        """Initialize the validator.

        Args:
            timeout: Default timeout for operations.
        """
        self.timeout = timeout or get_config().sandbox_timeout

    def validate(self, spec_json: str) -> tuple[bool, dict]:
        """Validate a spec in a sandbox.

        Args:
            spec_json: JSON string of the spec.

        Returns:
            Tuple of (passed, result_dict).
        """
        result = validate_spec_sandboxed(spec_json, timeout=self.timeout)

        if not result.success:
            return False, {
                "passed": False,
                "issues": [result.error or "Unknown error"],
                "stats": {},
                "traces": [],
                "sandbox_error": True,
                "timed_out": result.timed_out,
                "traceback": result.traceback,
            }

        return result.result.get("passed", False), result.result

    def train(
        self,
        spec_json: str,
        training_timesteps: int | None = None,
        eval_episodes: int | None = None,
        timeout: int | None = None,
    ) -> tuple[bool, dict]:
        """Train an agent on a spec in a sandbox.

        Args:
            spec_json: JSON string of the spec.
            training_timesteps: Number of training timesteps.
            eval_episodes: Number of evaluation episodes.
            timeout: Timeout for training.

        Returns:
            Tuple of (success, metrics_dict).
        """
        result = train_env_sandboxed(
            spec_json=spec_json,
            training_timesteps=training_timesteps,
            eval_episodes=eval_episodes,
            timeout=timeout or self.timeout * 10,  # Longer timeout for training
        )

        if not result.success:
            return False, {
                "error": result.error,
                "timed_out": result.timed_out,
                "traceback": result.traceback,
            }

        return True, result.result


# Convenience functions for direct use
def sandboxed_validate(spec_json: str) -> tuple[bool, dict]:
    """Validate a spec in a sandbox (convenience function)."""
    validator = SandboxedValidator()
    return validator.validate(spec_json)


def sandboxed_train(
    spec_json: str,
    training_timesteps: int | None = None,
    eval_episodes: int | None = None,
) -> tuple[bool, dict]:
    """Train on a spec in a sandbox (convenience function)."""
    validator = SandboxedValidator()
    return validator.train(spec_json, training_timesteps, eval_episodes)
