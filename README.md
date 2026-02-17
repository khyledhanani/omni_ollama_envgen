# OMNI-EPIC Environment Generation

An OMNI-EPIC-style recursive environment generation system that uses LLMs (via Ollama) to automatically create, validate, and evolve reinforcement learning environments.

## Overview

This system implements a recursive loop that:

1. **Generates** new gridworld environment specifications using an LLM
2. **Validates** each spec through static checks, smoke tests, and performance tests
3. **Trains** a Q-learning agent to measure environment learnability
4. **Stores** results in an archive (SQLite database)
5. **Evolves** new environments by mutating successful ones
6. **Repeats** to build a diverse curriculum of environments

The key insight is using a **JSON DSL** instead of arbitrary code generation. The LLM produces structured JSON specs that are compiled into environments by trusted code, eliminating security concerns and reducing failure modes.

## Installation

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running (or access to an OpenAI-compatible API)

### Setup

```bash
# Clone the repository
cd omni_ollama_envgen

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .

# For development
pip install -e ".[dev]"
```

### Configure Ollama

1. Install Ollama from https://ollama.com/
2. Pull a model:
   ```bash
   ollama pull llama3.2
   ```
3. Ensure Ollama is running:
   ```bash
   ollama serve
   ```

## Quick Start

### Run 5 iterations

```bash
python scripts/run_loop.py -n 5
```

### Run with specific model

```bash
python scripts/run_loop.py -n 10 --model llama3.2
```

### Run with verbose output

```bash
python scripts/run_loop.py -n 5 -v
```

## Configuration

Configuration can be set via environment variables or command-line arguments:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |
| `OLLAMA_MODEL` | `llama3.2` | Model name |
| `OLLAMA_API_KEY` | (none) | API key for Ollama Cloud |
| `OLLAMA_TIMEOUT` | `120` | Request timeout (seconds) |
| `OLLAMA_MAX_RETRIES` | `3` | LLM request retries on transient failures |
| `MAX_ITERATIONS` | `100` | Max loop iterations |
| `MAX_REPAIR_ATTEMPTS` | `3` | Repair attempts per spec |
| `NOVELTY_THRESHOLD` | `0.3` | Min novelty to accept |
| `MAX_GRID_SIZE` | `15` | Max grid dimension |
| `MAX_EPISODE_STEPS` | `200` | Max steps per episode |
| `TRAINING_TIMESTEPS` | `50000` | Training budget |
| `SANDBOX_TIMEOUT` | `30` | Sandbox timeout (seconds) |

### Using Ollama Cloud

To use Ollama Cloud with larger models like `qwen3-coder:480b`:

```bash
export OLLAMA_BASE_URL=https://ollama.com
export OLLAMA_API_KEY=your-ollama-cloud-api-key
export OLLAMA_MODEL=qwen3-coder:480b
export OLLAMA_TIMEOUT=300  # Larger models may need longer timeout
```

Then run:

```bash
python scripts/run_loop.py -n 5
```

### Using OpenAI-Compatible API

Set these environment variables:

```bash
export USE_OPENAI_API=true
export OPENAI_API_KEY=your-api-key
export OLLAMA_BASE_URL=https://api.openai.com
export OLLAMA_MODEL=gpt-4
```

## Project Structure

```
omni_ollama_envgen/
├── README.md
├── pyproject.toml
├── src/
│   └── omni/
│       ├── __init__.py
│       ├── config.py          # Configuration management
│       ├── spec_schema.py     # JSON DSL schema (Pydantic)
│       ├── compiler.py        # JSON -> Gymnasium environment
│       ├── validation.py      # Static, smoke, and perf tests
│       ├── sandbox.py         # Subprocess execution
│       ├── ollama_client.py   # LLM client with retries
│       ├── prompts.py         # Generation and repair prompts
│       ├── archive.py         # SQLite storage
│       ├── novelty.py         # Heuristic novelty scoring
│       ├── rl_train.py        # Q-learning trainer
│       └── loop.py            # Main orchestration
├── scripts/
│   ├── run_loop.py            # Main entry point
│   └── inspect_archive.py     # Archive inspection tool
├── data/
│   ├── archive.sqlite         # Environment database
│   ├── env_specs/             # Saved specs
│   └── logs/                  # LLM interaction logs
└── tests/
    ├── test_compiler.py
    └── test_validation.py
```

## Inspecting Results

### View archive summary

```bash
python scripts/inspect_archive.py
```

### List all trained environments

```bash
python scripts/inspect_archive.py --list
```

### Show specific environment

```bash
python scripts/inspect_archive.py --id abc123
```

### Render environment as ASCII

```bash
python scripts/inspect_archive.py --id abc123 --render
```

### Export environment spec

```bash
python scripts/inspect_archive.py --id abc123 --export my_env.json
```

## Environment Specification

Environments are defined using a JSON DSL. Here's an example:

```json
{
  "name": "key_door_maze",
  "description": "Collect key to open door and reach goal",
  "width": 8,
  "height": 8,
  "agent_start": {"x": 1, "y": 1},
  "entities": [
    {"type": "goal", "position": {"x": 6, "y": 6}},
    {"type": "key", "position": {"x": 2, "y": 5}, "color": "red"},
    {"type": "door", "position": {"x": 5, "y": 3}, "color": "red"},
    {"type": "wall", "position": {"x": 4, "y": 0}},
    {"type": "wall", "position": {"x": 4, "y": 1}},
    {"type": "wall", "position": {"x": 4, "y": 2}},
    {"type": "wall", "position": {"x": 4, "y": 3}},
    {"type": "wall", "position": {"x": 4, "y": 4}}
  ],
  "observation_type": "full_grid",
  "rewards": [
    {"event": "reach_goal", "reward": 1.0},
    {"event": "collect_key", "reward": 0.1},
    {"event": "step_penalty", "reward": -0.01}
  ],
  "termination": ["reach_goal", "max_steps"],
  "max_steps": 150
}
```

### Entity Types

- `wall`: Impassable barrier
- `goal`: Target location (ends episode on reach)
- `key`: Collectible (has `color`: red/blue/green/yellow)
- `door`: Blocks passage until opened with matching key
- `hazard`: Dangerous tile (can terminate episode)
- `moving_obstacle`: Patrols the grid (has `movement`: horizontal/vertical/patrol/random)

### Observation Types

- `full_grid`: Agent sees entire grid (default)
- `egocentric`: Agent sees local patch (set `egocentric_radius`)

## Running Tests

```bash
pytest tests/ -v
```

## How It Works

### 1. Generation

The LLM receives:
- The JSON schema with all field definitions
- Constraints (grid size, entity limits)
- Target difficulty band
- Recent environments to avoid duplicates

It outputs a JSON spec that gets validated against the Pydantic schema.

### 2. Validation

Each spec goes through:
1. **Static checks**: Schema validation, bounds checking
2. **Smoke tests**: Run random actions, verify no crashes
3. **Performance tests**: Ensure step() is fast enough

### 3. Repair Loop

If validation fails, the LLM receives the errors and attempts to fix the spec. This repeats up to `max_repair_attempts` times.

### 4. Training

A Q-learning agent trains for `training_timesteps` steps. We measure:
- Success rate (goal reached)
- Mean reward
- Learning progress (improvement from random baseline)

### 5. Mutation

Successful environments can be mutated to create variants:
- Add walls, keys, doors, hazards
- Add moving obstacles
- Increase grid size
- Switch to egocentric observation

### 6. Novelty

Environments are scored for novelty using heuristic comparison of:
- Grid dimensions
- Entity types and counts
- Layout signatures
- Reward/termination rules

Near-duplicates are rejected.

## Tips for Best Results

1. **Use a capable model**: Larger models produce better specs
2. **Start small**: Begin with a few iterations to tune prompts
3. **Monitor logs**: Check `data/logs/` for LLM interactions
4. **Adjust difficulty**: If too many easy/hard envs, tune prompts
5. **Increase training budget**: More timesteps = better metrics

## Troubleshooting

### "Connection refused" error

Ensure Ollama is running:
```bash
ollama serve
```

### JSON parsing errors

The LLM may produce invalid JSON. The repair loop should fix this. If persistent, try a different model or lower temperature.

### Environments are too easy/hard

Adjust the prompts in `prompts.py` or modify the difficulty selection in `select_target_difficulty()`.

### Training is slow

- Reduce `TRAINING_TIMESTEPS`
- Use smaller grids (`MAX_GRID_SIZE`)
- The Q-learning implementation is already fast for small grids

## License

MIT
