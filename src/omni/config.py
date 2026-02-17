"""Configuration management for OMNI environment generation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Load .env file if it exists.
# Uses python-dotenv if available, otherwise falls back to manual parsing.
def _load_env_file() -> None:
    """Load .env file from project root into os.environ."""
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    if not env_path.exists():
        return

    try:
        from dotenv import load_dotenv
        load_dotenv(env_path, override=False)
    except ImportError:
        # Manual fallback — parse KEY=VALUE lines
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip())

_load_env_file()


@dataclass
class Config:
    """Central configuration for the OMNI loop."""

    # Ollama settings
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2")
    )
    ollama_timeout: int = 120  # seconds
    ollama_max_retries: int = field(
        default_factory=lambda: int(os.getenv("OLLAMA_MAX_RETRIES", "3"))
    )

    # OpenAI-compatible mode (alternative to Ollama native)
    use_openai_api: bool = field(
        default_factory=lambda: os.getenv("USE_OPENAI_API", "false").lower() == "true"
    )
    # API key for Ollama Cloud or OpenAI-compatible endpoints
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OLLAMA_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    )

    # Loop settings
    max_iterations: int = 100
    max_repair_attempts: int = 3
    novelty_threshold: float = 0.3  # Minimum novelty to accept (0-1)

    # Grid environment bounds
    min_grid_size: int = 5
    max_grid_size: int = 30
    max_entities: int = 150
    max_episode_steps: int = 500

    # Validation settings
    smoke_test_seeds: int = 3
    smoke_test_steps: int = 100
    perf_test_steps: int = 1000
    max_step_time_ms: float = 5.0  # Max milliseconds per step
    sandbox_timeout: int = 30  # seconds

    # RL training settings
    training_timesteps: int = 50000
    eval_episodes: int = 30
    learning_rate: float = 0.1
    discount_factor: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995

    # Paths
    data_dir: Path = field(default_factory=lambda: Path("data"))
    archive_path: Path = field(default_factory=lambda: Path("data/archive.sqlite"))
    logs_dir: Path = field(default_factory=lambda: Path("data/logs"))
    specs_dir: Path = field(default_factory=lambda: Path("data/env_specs"))

    def __post_init__(self) -> None:
        """Ensure paths are Path objects and directories exist."""
        self.data_dir = Path(self.data_dir)
        self.archive_path = Path(self.archive_path)
        self.logs_dir = Path(self.logs_dir)
        self.specs_dir = Path(self.specs_dir)

        # Create directories
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.specs_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> Config:
        """Create config from environment variables."""
        return cls(
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            ollama_timeout=int(os.getenv("OLLAMA_TIMEOUT", "120")),
            ollama_max_retries=int(os.getenv("OLLAMA_MAX_RETRIES", "3")),
            max_iterations=int(os.getenv("MAX_ITERATIONS", "100")),
            max_repair_attempts=int(os.getenv("MAX_REPAIR_ATTEMPTS", "3")),
            novelty_threshold=float(os.getenv("NOVELTY_THRESHOLD", "0.3")),
            max_grid_size=int(os.getenv("MAX_GRID_SIZE", "30")),
            max_episode_steps=int(os.getenv("MAX_EPISODE_STEPS", "500")),
            training_timesteps=int(os.getenv("TRAINING_TIMESTEPS", "50000")),
            sandbox_timeout=int(os.getenv("SANDBOX_TIMEOUT", "30")),
        )


# Global config instance
_config: Config | None = None


def get_config() -> Config:
    """Get the global config instance."""
    global _config
    if _config is None:
        _config = Config.from_env()
    return _config


def set_config(config: Config) -> None:
    """Set the global config instance."""
    global _config
    _config = config
