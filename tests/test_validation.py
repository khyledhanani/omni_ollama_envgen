"""Tests for environment validation."""

import json
import sys
from pathlib import Path

import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from omni.compiler import compile_spec
from omni.spec_schema import EXAMPLE_SPEC, GridworldSpec
from omni.compiler import compile_spec
from omni.validation import (
    ValidationResult,
    format_validation_result,
    perf_test,
    smoke_test,
    static_check,
    validate_spec,
)


class TestStaticCheck:
    """Tests for static validation."""

    def test_valid_spec_passes(self):
        """Test that a valid spec passes static check."""
        spec_dict = EXAMPLE_SPEC.to_dict()
        result = static_check(spec_dict)
        assert result.passed is True
        assert len(result.issues) == 0

    def test_json_string_input(self):
        """Test static check with JSON string input."""
        spec_json = json.dumps(EXAMPLE_SPEC.to_dict())
        result = static_check(spec_json)
        assert result.passed is True

    def test_invalid_json_fails(self):
        """Test that invalid JSON fails."""
        result = static_check("{invalid json")
        assert result.passed is False
        assert any("Invalid JSON" in issue for issue in result.issues)

    def test_missing_goal_fails(self):
        """Test that spec without goal fails."""
        spec_dict = {
            "name": "no_goal",
            "description": "Missing goal",
            "width": 5,
            "height": 5,
            "agent_start": {"x": 1, "y": 1},
            "entities": [
                {"type": "wall", "position": {"x": 2, "y": 2}},
            ],
        }
        result = static_check(spec_dict)
        assert result.passed is False
        assert any("goal" in issue.lower() for issue in result.issues)

    def test_position_out_of_bounds_fails(self):
        """Test that out-of-bounds position fails."""
        spec_dict = {
            "name": "out_of_bounds",
            "description": "Position outside grid",
            "width": 5,
            "height": 5,
            "agent_start": {"x": 1, "y": 1},
            "entities": [
                {"type": "goal", "position": {"x": 10, "y": 10}},  # Out of bounds
            ],
        }
        result = static_check(spec_dict)
        assert result.passed is False

    def test_agent_surrounded_by_walls(self):
        """Test that completely surrounded agent is flagged."""
        spec_dict = {
            "name": "trapped",
            "description": "Agent trapped by walls",
            "width": 5,
            "height": 5,
            "agent_start": {"x": 2, "y": 2},
            "entities": [
                {"type": "goal", "position": {"x": 4, "y": 4}},
                {"type": "wall", "position": {"x": 1, "y": 2}},
                {"type": "wall", "position": {"x": 3, "y": 2}},
                {"type": "wall", "position": {"x": 2, "y": 1}},
                {"type": "wall", "position": {"x": 2, "y": 3}},
            ],
        }
        result = static_check(spec_dict)
        assert result.passed is False
        assert any("surrounded" in issue.lower() for issue in result.issues)


class TestSmokeTest:
    """Tests for runtime smoke testing."""

    def test_valid_env_passes_smoke_test(self):
        """Test that a valid environment passes smoke test."""
        # Use a simple spec that terminates quickly for the test
        simple_spec = GridworldSpec(
            name="simple_test",
            description="Simple environment for smoke test",
            width=5,
            height=5,
            agent_start={"x": 2, "y": 2},
            entities=[
                {"type": "goal", "position": {"x": 3, "y": 2}},  # Goal is adjacent
            ],
            max_steps=100,
        )
        env = compile_spec(simple_spec)
        result = smoke_test(env, num_seeds=3, num_steps=100)
        assert result.passed is True

    def test_smoke_test_records_traces(self):
        """Test that smoke test records execution traces."""
        env = compile_spec(EXAMPLE_SPEC)
        result = smoke_test(env, num_seeds=2, num_steps=50)
        assert len(result.traces) == 2
        assert all("steps" in trace for trace in result.traces)


class TestPerfTest:
    """Tests for performance testing."""

    def test_valid_env_passes_perf_test(self):
        """Test that a valid environment passes perf test."""
        env = compile_spec(EXAMPLE_SPEC)
        result = perf_test(env, num_steps=100)
        assert result.passed is True

    def test_perf_test_records_timing(self):
        """Test that perf test records timing stats."""
        env = compile_spec(EXAMPLE_SPEC)
        result = perf_test(env, num_steps=100)
        assert "avg_step_time_ms" in result.stats
        assert "max_step_time_ms" in result.stats
        assert result.stats["avg_step_time_ms"] > 0


class TestFullValidation:
    """Tests for the full validation pipeline."""

    def test_full_validation_valid_spec(self):
        """Test full validation on a valid spec."""
        spec_dict = EXAMPLE_SPEC.to_dict()
        result = validate_spec(spec_dict)
        assert result.passed is True

    def test_full_validation_json_input(self):
        """Test full validation with JSON string input."""
        spec_json = json.dumps(EXAMPLE_SPEC.to_dict())
        result = validate_spec(spec_json)
        assert result.passed is True


class TestValidationResult:
    """Tests for ValidationResult class."""

    def test_add_issue_sets_failed(self):
        """Test that adding an issue sets passed to False."""
        result = ValidationResult(passed=True)
        result.add_issue("Test issue")
        assert result.passed is False
        assert "Test issue" in result.issues

    def test_merge_combines_results(self):
        """Test that merge combines two results."""
        result1 = ValidationResult(passed=True, stats={"a": 1})
        result2 = ValidationResult(passed=False, issues=["Issue"], stats={"b": 2})

        result1.merge(result2)
        assert result1.passed is False
        assert "Issue" in result1.issues
        assert result1.stats["a"] == 1
        assert result1.stats["b"] == 2

    def test_bool_conversion(self):
        """Test boolean conversion."""
        passed = ValidationResult(passed=True)
        failed = ValidationResult(passed=False)

        assert bool(passed) is True
        assert bool(failed) is False


class TestFormatResult:
    """Tests for result formatting."""

    def test_format_passed_result(self):
        """Test formatting a passed result."""
        result = ValidationResult(passed=True, stats={"steps": 100})
        formatted = format_validation_result(result)
        assert "PASSED" in formatted
        assert "steps" in formatted

    def test_format_failed_result(self):
        """Test formatting a failed result."""
        result = ValidationResult(passed=False)
        result.add_issue("Test failure")
        formatted = format_validation_result(result)
        assert "FAILED" in formatted
        assert "Test failure" in formatted


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
