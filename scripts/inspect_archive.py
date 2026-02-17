#!/usr/bin/env python3
"""Inspect the environment archive.

Example usage:
    # Show summary
    python scripts/inspect_archive.py

    # List all trained environments
    python scripts/inspect_archive.py --list

    # Show details for a specific environment
    python scripts/inspect_archive.py --id abc123

    # Export environment spec to file
    python scripts/inspect_archive.py --id abc123 --export env.json
"""

import argparse
import json
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from omni.archive import Archive
from omni.config import Config, set_config


def print_summary(archive: Archive) -> None:
    """Print archive summary."""
    summary = archive.get_summary()

    print("\n" + "=" * 50)
    print("ARCHIVE SUMMARY")
    print("=" * 50)
    print(f"Total environments: {summary['total']}")
    print(f"  Trained: {summary['trained']}")
    print(f"  Failed: {summary['failed']}")
    print(f"  Pending: {summary['pending']}")
    print()
    print(f"Average novelty: {summary.get('avg_novelty') or 0:.3f}")
    print(f"Average difficulty: {summary.get('avg_difficulty') or 0:.3f}")
    print("=" * 50)


def list_environments(archive: Archive, status: str | None = None) -> None:
    """List environments in the archive."""
    if status:
        envs = archive.get_recent(limit=100, status=status)
    else:
        envs = archive.get_recent(limit=100)

    if not envs:
        print("No environments found.")
        return

    print("\n" + "=" * 80)
    print(f"{'ID':<10} {'Name':<25} {'Status':<10} {'Success':<10} {'Novelty':<10}")
    print("=" * 80)

    for env in envs:
        success = f"{env.success_rate:.1%}" if env.success_rate is not None else "N/A"
        novelty = f"{env.novelty_score:.3f}" if env.novelty_score is not None else "N/A"
        print(f"{env.id:<10} {env.name[:25]:<25} {env.status:<10} {success:<10} {novelty:<10}")

    print("=" * 80)
    print(f"Total: {len(envs)} environments")


def show_environment(archive: Archive, env_id: str) -> None:
    """Show details for a specific environment."""
    env = archive.get(env_id)

    if env is None:
        print(f"Environment {env_id} not found.")
        return

    print("\n" + "=" * 60)
    print(f"ENVIRONMENT: {env.id}")
    print("=" * 60)
    print(f"Name: {env.name}")
    print(f"Description: {env.description}")
    print(f"Status: {env.status}")
    print(f"Parent ID: {env.parent_id or 'None (root)'}")
    print(f"Created: {env.created_at}")
    print()

    if env.validation_passed is not None:
        print(f"Validation: {'PASSED' if env.validation_passed else 'FAILED'}")
        if env.validation_issues:
            print(f"Issues: {env.validation_issues}")
        if env.validation_stats:
            print(f"Stats: {json.dumps(env.validation_stats, indent=2)}")
        print()

    if env.training_metrics:
        print("Training Metrics:")
        for key, value in env.training_metrics.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")
        print()

    if env.novelty_score is not None:
        print(f"Novelty Score: {env.novelty_score:.3f}")
    if env.difficulty_estimate is not None:
        print(f"Difficulty Estimate: {env.difficulty_estimate:.3f}")

    print("\n--- SPEC ---")
    print(json.dumps(env.spec, indent=2))
    print("=" * 60)


def export_environment(archive: Archive, env_id: str, output_path: str) -> None:
    """Export environment spec to a file."""
    env = archive.get(env_id)

    if env is None:
        print(f"Environment {env_id} not found.")
        return

    with open(output_path, "w") as f:
        json.dump(env.spec, f, indent=2)

    print(f"Exported {env.name} to {output_path}")


def render_environment(archive: Archive, env_id: str) -> None:
    """Render an environment as ASCII."""
    env = archive.get(env_id)

    if env is None:
        print(f"Environment {env_id} not found.")
        return

    from omni.compiler import compile_from_dict

    try:
        gym_env = compile_from_dict(env.spec)
        gym_env.reset(seed=42)
        ascii_render = gym_env._render_ansi()

        print(f"\n{env.name}:")
        print(ascii_render)
        print("\nLegend: A=Agent, G=Goal, #=Wall, X=Hazard, O=Obstacle")
        print("        r/b/g/y=Keys, R/B/G/Y=Doors")
    except Exception as e:
        print(f"Failed to render: {e}")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Inspect the environment archive")
    parser.add_argument(
        "--archive",
        type=str,
        default="data/archive.sqlite",
        help="Path to archive database",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all environments",
    )
    parser.add_argument(
        "--status",
        type=str,
        choices=["trained", "failed", "pending", "validated"],
        help="Filter by status (with --list)",
    )
    parser.add_argument(
        "--id",
        type=str,
        help="Show details for a specific environment ID",
    )
    parser.add_argument(
        "--export",
        type=str,
        help="Export environment spec to file (requires --id)",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render environment as ASCII (requires --id)",
    )

    args = parser.parse_args()

    # Set up config
    config = Config()
    config.archive_path = Path(args.archive)
    set_config(config)

    # Create archive
    archive = Archive(config.archive_path)

    if args.id:
        if args.export:
            export_environment(archive, args.id, args.export)
        elif args.render:
            render_environment(archive, args.id)
        else:
            show_environment(archive, args.id)
    elif args.list:
        list_environments(archive, status=args.status)
    else:
        print_summary(archive)


if __name__ == "__main__":
    main()
