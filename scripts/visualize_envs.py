#!/usr/bin/env python3
"""Visualize generated environments.

Examples:
    # Show all trained environments as ASCII
    python scripts/visualize_envs.py

    # Show specific environment
    python scripts/visualize_envs.py --id abc123

    # Show environments with matplotlib (graphical)
    python scripts/visualize_envs.py --gui

    # Watch an environment run with random actions
    python scripts/visualize_envs.py --id abc123 --animate

    # Train Q-learning and watch it play
    python scripts/visualize_envs.py --id abc123 --qlearn

    # Train Q-learning with more steps
    python scripts/visualize_envs.py --id abc123 --qlearn --train-steps 10000

    # Show environment family tree (mutations)
    python scripts/visualize_envs.py --tree

    # Export all environments to a text file
    python scripts/visualize_envs.py --export envs.txt

    # Export with full JSON specs
    python scripts/visualize_envs.py --export envs.txt --full
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from omni.archive import Archive
from omni.compiler import compile_from_dict
from omni.config import Config, set_config
from omni.rl_train import train_agent, QLearningAgent

# ASCII rendering symbols
CELL_CHARS = {
    0: "·",   # Empty (using middle dot for visibility)
    1: "W",   # Wall
    2: "X",   # Goal
    3: "r",   # Key red
    4: "b",   # Key blue
    5: "g",   # Key green
    6: "y",   # Key yellow
    7: "R",   # Door red
    8: "B",   # Door blue
    9: "G",   # Door green
    10: "Y",  # Door yellow
    11: "H",  # Hazard
    12: "O",  # Moving obstacle
    13: "A",  # Agent
}

# Colors for terminal output (ANSI)
COLORS = {
    "reset": "\033[0m",
    "red": "\033[91m",
    "green": "\033[92m",
    "yellow": "\033[93m",
    "blue": "\033[94m",
    "magenta": "\033[95m",
    "cyan": "\033[96m",
    "white": "\033[97m",
    "gray": "\033[90m",
}


def colorize(text: str, color: str) -> str:
    """Add ANSI color to text."""
    return f"{COLORS.get(color, '')}{text}{COLORS['reset']}"


def render_env_colored(env) -> str:
    """Render environment with colored ASCII."""
    obs = env._get_full_grid_observation()
    lines = []

    # Top border
    lines.append("┌" + "─" * (env.width * 2 + 1) + "┐")

    for y in range(env.height):
        row = "│ "
        for x in range(env.width):
            cell = obs[y, x]
            char = CELL_CHARS.get(cell, "?")

            # Colorize based on cell type
            if cell == 0:  # Empty
                char = colorize(char, "gray")
            elif cell == 1:  # Wall
                char = colorize(char, "white")
            elif cell == 2:  # Goal
                char = colorize(char, "green")
            elif cell in (3, 7):  # Red key/door
                char = colorize(char, "red")
            elif cell in (4, 8):  # Blue key/door
                char = colorize(char, "blue")
            elif cell in (5, 9):  # Green key/door
                char = colorize(char, "green")
            elif cell in (6, 10):  # Yellow key/door
                char = colorize(char, "yellow")
            elif cell == 11:  # Hazard
                char = colorize(char, "red")
            elif cell == 12:  # Obstacle
                char = colorize(char, "magenta")
            elif cell == 13:  # Agent
                char = colorize(char, "cyan")

            row += char + " "
        row += "│"
        lines.append(row)

    # Bottom border
    lines.append("└" + "─" * (env.width * 2 + 1) + "┘")

    return "\n".join(lines)


def print_env_info(record, env) -> None:
    """Print environment information."""
    print(f"\n{'='*60}")
    print(f"ID: {colorize(record.id, 'cyan')}  Name: {colorize(record.name, 'green')}")
    print(f"{'='*60}")
    print(f"Description: {record.description}")
    print(f"Size: {env.width}x{env.height}  Max Steps: {record.spec.get('max_steps', 100)}")

    if record.training_metrics:
        sr = record.training_metrics.get('success_rate', 0)
        sr_color = "green" if sr > 0.5 else "yellow" if sr > 0.2 else "red"
        print(f"Success Rate: {colorize(f'{sr:.1%}', sr_color)}  "
              f"Mean Reward: {record.training_metrics.get('mean_reward', 0):.3f}")

    if record.novelty_score:
        print(f"Novelty: {record.novelty_score:.3f}")

    if record.parent_id:
        print(f"Parent: {record.parent_id}")

    print()


def show_environment(
    archive: Archive,
    env_id: str,
    animate: bool = False,
    qlearn: bool = False,
    train_steps: int = 5000,
) -> None:
    """Show a single environment.
    
    Args:
        archive: The archive containing environments.
        env_id: ID of environment to show.
        animate: If True, animate with random actions.
        qlearn: If True, train Q-learning and watch it play.
        train_steps: Training steps for Q-learning.
    """
    record = archive.get(env_id)
    if not record:
        print(f"Environment {env_id} not found.")
        return

    env = compile_from_dict(record.spec)
    env.reset(seed=42)

    print_env_info(record, env)
    print(render_env_colored(env))
    print()
    print("Legend: A=Agent X=Goal W=Wall H=Hazard O=Obstacle")
    print("        r/b/g/y=Keys R/B/G/Y=Doors")

    if qlearn:
        animate_qlearning(env, record.name, training_steps=train_steps)
    elif animate:
        animate_environment(env, record.name)


def animate_environment(env, name: str, steps: int = 50, delay: float = 0.2) -> None:
    """Animate an environment with random actions."""
    print(f"\n{colorize('Animating with random actions...', 'yellow')} (Ctrl+C to stop)\n")

    env.reset(seed=42)
    total_reward = 0

    try:
        for step in range(steps):
            # Clear screen and move cursor up
            print(f"\033[{env.height + 5}A", end="")

            action = env.action_space.sample()
            action_names = ["↑ UP", "↓ DOWN", "← LEFT", "→ RIGHT"]

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            print(render_env_colored(env))
            print(f"\nStep: {step+1:3d}  Action: {action_names[action]:8s}  "
                  f"Reward: {reward:+.2f}  Total: {total_reward:+.2f}")

            if terminated:
                print(colorize("\n✓ Goal reached!", "green"))
                break
            if truncated:
                print(colorize("\n✗ Episode truncated (max steps)", "yellow"))
                break

            time.sleep(delay)
    except KeyboardInterrupt:
        print("\nAnimation stopped.")


def animate_qlearning(env, name: str, training_steps: int = 5000,
                      episodes: int = 5, delay: float = 0.15) -> None:
    """Train Q-learning agent and watch it play.
    
    Args:
        env: The environment to train/play on.
        name: Environment name for display.
        training_steps: Number of training timesteps.
        episodes: Number of episodes to watch after training.
        delay: Delay between animation frames in seconds.
    """
    print(f"\n{colorize('Training Q-learning agent...', 'yellow')} ({training_steps} steps)")
    
    # Train the agent
    agent = train_agent(env, timesteps=training_steps)
    
    print(f"{colorize('Training complete!', 'green')} Epsilon: {agent.epsilon:.3f}")
    print(f"Q-table size: {len(agent.q_table)} states")
    print(f"\n{colorize('Watching trained agent play...', 'cyan')} (Ctrl+C to stop)\n")
    
    # Show initial state
    env.reset(seed=0)
    print(render_env_colored(env))
    print("\n" + " " * 60)  # Placeholder lines for stats
    time.sleep(1)
    
    successes = 0
    
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=ep + 1000)  # Different seeds than training
            total_reward = 0
            step = 0
            
            while True:
                # Move cursor up to overwrite previous frame
                print(f"\033[{env.height + 5}A", end="")
                
                # Select action greedily (no exploration)
                action = agent.select_action(obs, greedy=True)
                action_names = ["↑ UP", "↓ DOWN", "← LEFT", "→ RIGHT"]
                
                obs, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
                step += 1
                
                print(render_env_colored(env))
                print(f"\nEpisode: {ep+1}/{episodes}  Step: {step:3d}  "
                      f"Action: {action_names[action]:8s}  "
                      f"Reward: {reward:+.2f}  Total: {total_reward:+.2f}")
                
                if terminated:
                    if total_reward > 0:
                        successes += 1
                        print(colorize(f"✓ Goal reached in {step} steps!", "green") + " " * 20)
                    else:
                        print(colorize("✗ Failed (hazard?)", "red") + " " * 20)
                    time.sleep(1)
                    break
                if truncated:
                    print(colorize("✗ Max steps reached", "yellow") + " " * 20)
                    time.sleep(1)
                    break
                
                time.sleep(delay)
        
        print(f"\n{colorize('Summary:', 'cyan')} {successes}/{episodes} episodes successful "
              f"({successes/episodes:.0%})")
              
    except KeyboardInterrupt:
        print("\n\nAnimation stopped.")


def show_all_environments(archive: Archive, limit: int = 20) -> None:
    """Show all trained environments."""
    records = archive.get_trained(limit=limit)

    if not records:
        print("No trained environments in archive.")
        return

    print(f"\n{colorize(f'Showing {len(records)} trained environments:', 'cyan')}\n")

    for record in records:
        try:
            env = compile_from_dict(record.spec)
            env.reset(seed=42)

            print_env_info(record, env)
            print(render_env_colored(env))
            print()
        except Exception as e:
            print(f"Error rendering {record.id}: {e}")
            continue


def show_family_tree(archive: Archive) -> None:
    """Show environment family tree (parent-child relationships)."""
    records = archive.get_trained(limit=100)

    if not records:
        print("No environments in archive.")
        return

    # Build tree structure
    children: dict[str | None, list] = {None: []}
    for r in records:
        if r.parent_id not in children:
            children[r.parent_id] = []
        children[r.parent_id].append(r)

    print(f"\n{colorize('Environment Family Tree:', 'cyan')}\n")

    def print_tree(parent_id: str | None, indent: int = 0) -> None:
        if parent_id not in children:
            return
        for record in children[parent_id]:
            prefix = "  " * indent + ("├── " if indent > 0 else "")
            sr = record.success_rate
            sr_str = f"{sr:.0%}" if sr else "N/A"
            sr_color = "green" if sr and sr > 0.5 else "yellow" if sr and sr > 0.2 else "red"

            print(f"{prefix}{colorize(record.id, 'cyan')} "
                  f"{record.name[:25]:25s} "
                  f"[{colorize(sr_str, sr_color)}]")
            print_tree(record.id, indent + 1)

    # Print roots (no parent)
    print_tree(None)


def show_with_matplotlib(archive: Archive, env_id: str | None = None) -> None:
    """Show environments using matplotlib."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib.colors import ListedColormap
        import numpy as np
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib")
        return

    if env_id:
        records = [archive.get(env_id)]
        if not records[0]:
            print(f"Environment {env_id} not found.")
            return
    else:
        records = archive.get_trained(limit=9)

    if not records:
        print("No environments to display.")
        return

    # Create color map
    colors = [
        '#FFFFFF',  # 0: Empty - white
        '#404040',  # 1: Wall - dark gray
        '#00FF00',  # 2: Goal - green
        '#FF6B6B',  # 3: Key red
        '#6B6BFF',  # 4: Key blue
        '#6BFF6B',  # 5: Key green
        '#FFFF6B',  # 6: Key yellow
        '#CC0000',  # 7: Door red
        '#0000CC',  # 8: Door blue
        '#00CC00',  # 9: Door green
        '#CCCC00',  # 10: Door yellow
        '#FF0000',  # 11: Hazard - bright red
        '#FF00FF',  # 12: Obstacle - magenta
        '#00FFFF',  # 13: Agent - cyan
    ]
    cmap = ListedColormap(colors)

    # Determine grid layout
    n = len(records)
    cols = min(3, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    if n == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]

    for idx, record in enumerate(records):
        row, col = idx // cols, idx % cols
        ax = axes[row][col] if rows > 1 else axes[0][col]

        try:
            env = compile_from_dict(record.spec)
            env.reset(seed=42)
            obs = env._get_full_grid_observation()

            ax.imshow(obs, cmap=cmap, vmin=0, vmax=13)
            ax.set_title(f"{record.name}\nSuccess: {record.success_rate:.0%}"
                        if record.success_rate else record.name, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])

            # Add grid lines
            for i in range(env.width + 1):
                ax.axvline(i - 0.5, color='gray', linewidth=0.5)
            for i in range(env.height + 1):
                ax.axhline(i - 0.5, color='gray', linewidth=0.5)

        except Exception as e:
            ax.text(0.5, 0.5, f"Error:\n{e}", ha='center', va='center')
            ax.set_title(record.name)

    # Hide unused subplots
    for idx in range(n, rows * cols):
        row, col = idx // cols, idx % cols
        axes[row][col].axis('off')

    plt.tight_layout()
    plt.savefig("data/environments.png", dpi=150)
    print(f"Saved visualization to data/environments.png")
    plt.show()


def export_all_environments(archive: Archive, output_path: str, full_spec: bool = False) -> None:
    """Export all environments to a text file.

    Args:
        archive: The archive to export from.
        output_path: Path to output text file.
        full_spec: If True, include full JSON specs.
    """
    from datetime import datetime

    # Get ALL environments (not just trained)
    conn = archive._get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM environments ORDER BY created_at ASC"
        ).fetchall()
        records = [archive._row_to_record(row) for row in rows]
    finally:
        conn.close()

    if not records:
        print("No environments in archive.")
        return

    with open(output_path, "w") as f:
        # Header
        f.write("=" * 80 + "\n")
        f.write("OMNI ENVIRONMENT GENERATION LOG\n")
        f.write(f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Environments: {len(records)}\n")
        f.write("=" * 80 + "\n\n")

        # Summary stats
        trained = sum(1 for r in records if r.status == "trained")
        failed = sum(1 for r in records if r.status == "failed")
        success_rates = [r.success_rate for r in records if r.success_rate is not None]
        avg_success = sum(success_rates) / len(success_rates) if success_rates else 0

        f.write("SUMMARY\n")
        f.write("-" * 40 + "\n")
        f.write(f"Trained:        {trained}\n")
        f.write(f"Failed:         {failed}\n")
        f.write(f"Avg Success:    {avg_success:.1%}\n")
        f.write("\n")

        # Each environment
        for i, record in enumerate(records, 1):
            f.write("=" * 80 + "\n")
            f.write(f"ENVIRONMENT #{i}\n")
            f.write("=" * 80 + "\n\n")

            # Basic info
            f.write(f"ID:          {record.id}\n")
            f.write(f"Name:        {record.name}\n")
            f.write(f"Description: {record.description}\n")
            f.write(f"Status:      {record.status}\n")
            f.write(f"Created:     {record.created_at}\n")
            if record.parent_id:
                f.write(f"Parent ID:   {record.parent_id}\n")
            f.write("\n")

            # Grid info from spec
            spec = record.spec
            f.write(f"Grid Size:   {spec.get('width', '?')}x{spec.get('height', '?')}\n")
            f.write(f"Max Steps:   {spec.get('max_steps', '?')}\n")
            f.write(f"Obs Type:    {spec.get('observation_type', 'full_grid')}\n")

            # Entity counts
            entities = spec.get("entities", [])
            entity_types = {}
            for e in entities:
                etype = e.get("type", "unknown")
                entity_types[etype] = entity_types.get(etype, 0) + 1

            f.write(f"Entities:    {len(entities)} total\n")
            for etype, count in sorted(entity_types.items()):
                f.write(f"  - {etype}: {count}\n")
            f.write("\n")

            # Render ASCII grid
            try:
                env = compile_from_dict(spec)
                env.reset(seed=42)
                obs = env._get_full_grid_observation()

                f.write("Grid Layout:\n")
                f.write("┌" + "─" * (env.width * 2 + 1) + "┐\n")
                for y in range(env.height):
                    row = "│ "
                    for x in range(env.width):
                        cell = obs[y, x]
                        char = CELL_CHARS.get(cell, "?")
                        row += char + " "
                    row += "│\n"
                    f.write(row)
                f.write("└" + "─" * (env.width * 2 + 1) + "┘\n")
                f.write("(A=Agent X=Goal W=Wall H=Hazard O=Obstacle r/b/g/y=Keys R/B/G/Y=Doors)\n")
                f.write("\n")
            except Exception as e:
                f.write(f"[Could not render grid: {e}]\n\n")

            # Validation results
            if record.validation_passed is not None:
                f.write(f"Validation:  {'PASSED' if record.validation_passed else 'FAILED'}\n")
                if record.validation_issues:
                    f.write("Issues:\n")
                    for issue in record.validation_issues:
                        f.write(f"  - {issue}\n")
                f.write("\n")

            # Training metrics
            if record.training_metrics:
                f.write("Training Metrics:\n")
                f.write(f"  Success Rate:    {record.training_metrics.get('success_rate', 0):.1%}\n")
                f.write(f"  Mean Reward:     {record.training_metrics.get('mean_reward', 0):.4f}\n")
                f.write(f"  Steps to Goal:   {record.training_metrics.get('mean_steps_to_goal', 'N/A')}\n")
                f.write(f"  Training Time:   {record.training_metrics.get('training_time', 0):.2f}s\n")
                f.write(f"  Learning Prog:   {record.training_metrics.get('learning_progress', 0):.3f}\n")
                f.write("\n")

            # Novelty and difficulty
            if record.novelty_score is not None:
                f.write(f"Novelty Score:     {record.novelty_score:.3f}\n")
            if record.difficulty_estimate is not None:
                f.write(f"Difficulty Est:    {record.difficulty_estimate:.3f}\n")
            f.write("\n")

            # Full spec JSON (optional)
            if full_spec:
                f.write("Full Specification (JSON):\n")
                f.write("-" * 40 + "\n")
                f.write(json.dumps(spec, indent=2))
                f.write("\n")

            # Rewards and termination
            rewards = spec.get("rewards", [])
            if rewards:
                f.write("Reward Rules:\n")
                for r in rewards:
                    f.write(f"  {r.get('event', '?')}: {r.get('reward', 0):+.2f}\n")
                f.write("\n")

            termination = spec.get("termination", [])
            if termination:
                f.write(f"Termination: {', '.join(termination)}\n")

            f.write("\n")

        # Footer
        f.write("=" * 80 + "\n")
        f.write("END OF LOG\n")
        f.write("=" * 80 + "\n")

    print(f"Exported {len(records)} environments to {output_path}")
    print(f"File size: {Path(output_path).stat().st_size / 1024:.1f} KB")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Visualize generated environments")
    parser.add_argument(
        "--archive",
        type=str,
        default="data/archive.sqlite",
        help="Path to archive database",
    )
    parser.add_argument(
        "--id",
        type=str,
        help="Show specific environment by ID",
    )
    parser.add_argument(
        "--animate",
        action="store_true",
        help="Animate environment with random actions",
    )
    parser.add_argument(
        "--qlearn",
        action="store_true",
        help="Train Q-learning agent and watch it play",
    )
    parser.add_argument(
        "--train-steps",
        type=int,
        default=5000,
        help="Training steps for Q-learning (default: 5000)",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Show graphical visualization with matplotlib",
    )
    parser.add_argument(
        "--tree",
        action="store_true",
        help="Show environment family tree",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Max environments to show (default: 10)",
    )
    parser.add_argument(
        "--export",
        type=str,
        metavar="FILE",
        help="Export all environments to a text file",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Include full JSON specs in export (use with --export)",
    )

    args = parser.parse_args()

    # Set up config
    config = Config()
    config.archive_path = Path(args.archive)
    set_config(config)

    # Check if archive exists
    if not Path(args.archive).exists():
        print(f"Archive not found at {args.archive}")
        print("Run the generation loop first: python scripts/run_loop.py -n 5")
        return

    archive = Archive(config.archive_path)

    if archive.count() == 0:
        print("Archive is empty.")
        print("Run the generation loop first: python scripts/run_loop.py -n 5")
        return

    if args.export:
        export_all_environments(archive, args.export, full_spec=args.full)
    elif args.tree:
        show_family_tree(archive)
    elif args.gui:
        show_with_matplotlib(archive, args.id)
    elif args.id:
        show_environment(
            archive,
            args.id,
            animate=args.animate,
            qlearn=args.qlearn,
            train_steps=args.train_steps,
        )
    else:
        show_all_environments(archive, limit=args.limit)


if __name__ == "__main__":
    main()
