# Quick Start Guide - OMNI Environment Generation

## Prerequisites

1. **Python 3.10+** installed
2. **Ollama** installed and running (or API access to Ollama Cloud/OpenAI)

## Step 1: Install Ollama (if using local)

```bash
# Download from: https://ollama.com/
# Or use homebrew on macOS:
brew install ollama

# Start Ollama server
ollama serve

# Pull a model (in another terminal)
ollama pull llama3.2
```

## Step 2: Set Up Python Environment

```bash
# Navigate to project directory
cd omni_ollama_envgen

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows (PowerShell):
# .\venv\Scripts\Activate.ps1

# Install dependencies
pip install -e .
```

## Step 3: Configure Environment Variables

```bash
# Copy the example .env file
cp .env.example .env

# Edit .env with your settings (optional - defaults work for local Ollama)
# nano .env
# or
# code .env
```

**For local Ollama (default)**, the `.env` file can be minimal:
```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
MAX_ITERATIONS=10
```

**For Ollama Cloud:**
```env
OLLAMA_BASE_URL=https://ollama.com
OLLAMA_API_KEY=your-api-key-here
OLLAMA_MODEL=qwen3-coder:480b
OLLAMA_TIMEOUT=300
```

## Step 4: Run the Generation Loop

```bash
# Run 5 iterations (quick test)
python scripts/run_loop.py -n 5

# Run 10 iterations with verbose output
python scripts/run_loop.py -n 10 -v

# Run with custom model (overrides .env)
python scripts/run_loop.py -n 5 --model llama3.2

# Run with all defaults from .env
python scripts/run_loop.py
```

### Advanced: Using ASCII Examples in Prompts

**NEW FEATURE**: The generation loop now automatically includes ASCII visualizations of successful environments in the prompts sent to the LLM. This helps the model generate better environments by learning from past successes.

```bash
# Run with ASCII examples (enabled by default)
python scripts/run_loop.py -n 10

# Include more examples (default is 3)
python scripts/run_loop.py -n 10 --num-examples 5

# Disable ASCII examples (use only JSON examples)
python scripts/run_loop.py -n 10 --no-ascii-examples
```

**How it works:**
1. The loop fetches top-performing environments from the archive (balanced by success rate and novelty)
2. Converts them to ASCII art representations
3. Includes them in the prompt so the LLM can see what successful environments look like
4. The LLM generates new environments inspired by these examples

**Example ASCII representation in prompt:**
```
┌─────────────────┐
│ A · W · · r · · │
│ · · W · · · · · │
│ · · · · W R · X │
└─────────────────┘
(A=Agent X=Goal W=Wall r=Key R=Door)
```

This feature is especially useful after the first few iterations when you have successful environments in the archive.

## Step 5: Inspect Results

```bash
# View archive summary
python scripts/inspect_archive.py

# List all trained environments
python scripts/inspect_archive.py --list

# Show specific environment
python scripts/inspect_archive.py --id <env_id>

# Export environment spec
python scripts/inspect_archive.py --id <env_id> --export my_env.json
```

## Step 6: Visualize Environments

```bash
# Show all environments as ASCII art
python scripts/visualize_envs.py

# Show specific environment
python scripts/visualize_envs.py --id <env_id>

# Animate with random actions
python scripts/visualize_envs.py --id <env_id> --animate

# Train Q-learning and watch it play
python scripts/visualize_envs.py --id <env_id> --qlearn

# Show family tree of mutations
python scripts/visualize_envs.py --tree

# Export all environments to text file
python scripts/visualize_envs.py --export all_envs.txt
```

## Step 7: Generate from Specific Examples

Use the new script to generate environments based on specific examples from your archive:

```bash
# Generate using top 3 environments (balanced by success & novelty)
python scripts/generate_from_examples.py

# Generate using specific environment IDs
python scripts/generate_from_examples.py --ids abc123 def456

# Generate using top 5 by success rate
python scripts/generate_from_examples.py --top-by success_rate --num 5

# Generate using most novel environments
python scripts/generate_from_examples.py --top-by novelty --num 3

# Generate with validation
python scripts/generate_from_examples.py --validate

# Generate and save to file
python scripts/generate_from_examples.py --output my_env.json --validate

# Target specific difficulty
python scripts/generate_from_examples.py --difficulty hard --num 5
```

**Selection criteria:**
- `success_rate`: Pick environments with highest success rates
- `novelty`: Pick most novel/unique environments  
- `difficulty`: Pick hardest environments (lowest success rates)
- `combined` (default): Balance success rate, novelty, and medium difficulty

## Troubleshooting

### "Connection refused" error
Make sure Ollama is running:
```bash
ollama serve
```

### "Model not found" error
Pull the model first:
```bash
ollama pull llama3.2
```

### Import errors
Reinstall dependencies:
```bash
pip install -e .
```

### Slow training
Reduce training steps in `.env`:
```env
TRAINING_TIMESTEPS=10000
```

## Output Files

- `data/archive.sqlite` - SQLite database with all environments
- `data/logs/` - LLM interaction logs (JSON)
- `data/env_specs/` - Saved environment specifications
- `env` or `envs` - Exported environment visualizations

## Advanced Usage

### Using Different Models

```bash
# Local Ollama models
python scripts/run_loop.py --model mistral
python scripts/run_loop.py --model codellama

# Via .env file
OLLAMA_MODEL=qwen3-coder:480b
```

### Adjusting Difficulty

Edit `.env` to control environment complexity:
```env
MAX_GRID_SIZE=20          # Larger grids
MAX_EPISODE_STEPS=300     # Longer episodes
TRAINING_TIMESTEPS=100000 # More training
```

### Running Tests

```bash
pytest tests/ -v
```

## Quick Command Reference

```bash
# Complete workflow
python scripts/run_loop.py -n 5              # Generate environments
python scripts/inspect_archive.py --list      # List results
python scripts/visualize_envs.py             # View environments
python scripts/visualize_envs.py --export out.txt  # Export all
```
