# Quick Reference - ASCII Examples Feature

## TL;DR

Your environment generator now shows the LLM ASCII art of successful past environments so it can learn from them. It's enabled by default and just works.

## Basic Usage

```bash
# Default: Auto-includes 3 ASCII examples from archive
python scripts/run_loop.py -n 10

# More examples = more inspiration
python scripts/run_loop.py -n 10 --num-examples 5

# Turn it off (compare results)
python scripts/run_loop.py -n 10 --no-ascii-examples
```

## Manual Generation

```bash
# Use your best environments as examples
python scripts/generate_from_examples.py

# Pick specific ones
python scripts/generate_from_examples.py --ids abc123 def456

# Most novel environments
python scripts/generate_from_examples.py --top-by novelty --num 5

# Generate hard environment from hardest examples
python scripts/generate_from_examples.py --top-by difficulty --difficulty hard
```

## What It Does

**Before** (JSON only):
```
{
  "name": "Simple Maze",
  "width": 7,
  "height": 7,
  "entities": [...]
}
```

**Now** (JSON + ASCII):
```
┌───────────────┐
│ A · W · · · · │
│ · · W · W W · │
│ · · · · W · X │
└───────────────┘
Success Rate: 65%
```

The LLM sees the spatial layout and generates better environments.

## Find Good Examples

```bash
# See what you have
python scripts/visualize_envs.py

# Show family tree
python scripts/visualize_envs.py --tree

# Inspect specific one
python scripts/visualize_envs.py --id abc123

# Export all to study them
python scripts/visualize_envs.py --export all_envs.txt --full
```

## When to Use

- ✅ **After first 3-5 iterations** - You have examples to learn from
- ✅ **For higher quality** - Environments will be better balanced
- ✅ **For consistency** - Learn design patterns from successful envs
- ❌ **Very first run** - No archive yet, it auto-disables
- ❌ **For pure exploration** - Use `--no-ascii-examples` instead

## Pro Tips

1. **Start vanilla, then enable**:
   ```bash
   # First run: build archive
   python scripts/run_loop.py -n 5 --no-ascii-examples
   
   # Later runs: learn from archive
   python scripts/run_loop.py -n 20
   ```

2. **Find sweet spot**:
   ```bash
   # Try different numbers
   python scripts/run_loop.py -n 5 --num-examples 1
   python scripts/run_loop.py -n 5 --num-examples 3  # default
   python scripts/run_loop.py -n 5 --num-examples 5
   ```

3. **Target specific difficulty**:
   ```bash
   # Generate from easy envs to make medium one
   python scripts/generate_from_examples.py --top-by success_rate --difficulty medium
   
   # Generate from hard envs to make very hard one
   python scripts/generate_from_examples.py --top-by difficulty --difficulty hard
   ```

## Troubleshooting

**"No trained environments"** → Run loop first to build archive
**"Generation fails"** → Try fewer examples: `--num-examples 1`
**"All similar"** → Use `--no-ascii-examples` or target different criteria

## Files to Check

- `data/logs/` - See prompts with ASCII examples in them
- `ASCII_EXAMPLES_FEATURE.md` - Full documentation
- `FEATURE_SUMMARY.md` - What was implemented

---

**That's it!** The feature is enabled by default and works automatically. Enjoy better environment generation! 🎮
