#!/usr/bin/env python3
"""Generate new environments based on specific examples from the archive.

This script allows you to manually select environments and generate
new ones inspired by them using ASCII visualizations.

Examples:
    # Generate using top 3 environments
    python scripts/generate_from_examples.py

    # Generate using specific environment IDs
    python scripts/generate_from_examples.py --ids abc123 def456

    # Generate using top performers by success rate
    python scripts/generate_from_examples.py --top-by success_rate --num 5

    # Generate using most novel environments
    python scripts/generate_from_examples.py --top-by novelty --num 3
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from omni.archive import Archive
from omni.config import Config, set_config
from omni.ollama_client import LLMClient
from omni.prompts import (
    GENERATOR_SYSTEM_PROMPT,
    build_generator_prompt,
    format_environment_examples,
)
from omni.sandbox import SandboxedValidator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate new environments from specific examples"
    )
    parser.add_argument(
        "--archive",
        type=str,
        default="data/archive.sqlite",
        help="Path to archive database",
    )
    parser.add_argument(
        "--ids",
        type=str,
        nargs="+",
        help="Specific environment IDs to use as examples",
    )
    parser.add_argument(
        "--top-by",
        type=str,
        choices=["success_rate", "novelty", "difficulty"],
        default="combined",
        help="Criteria for selecting top environments (default: combined)",
    )
    parser.add_argument(
        "--num",
        type=int,
        default=3,
        help="Number of example environments to use (default: 3)",
    )
    parser.add_argument(
        "--difficulty",
        type=str,
        choices=["easy", "medium", "hard"],
        default="medium",
        help="Target difficulty for new environment (default: medium)",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Save generated spec to this file (optional)",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate the generated spec",
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Override model from config",
    )

    args = parser.parse_args()

    # Set up config
    config = Config.from_env()
    if args.model:
        config.ollama_model = args.model
    set_config(config)

    # Check archive exists
    archive_path = Path(args.archive)
    if not archive_path.exists():
        logger.error(f"Archive not found at {args.archive}")
        logger.info("Run the generation loop first: python scripts/run_loop.py -n 5")
        return

    archive = Archive(archive_path)

    if archive.count(status="trained") == 0:
        logger.error("No trained environments in archive")
        logger.info("Run the generation loop first: python scripts/run_loop.py -n 5")
        return

    # Get example environments
    if args.ids:
        # Use specific IDs
        examples = []
        for env_id in args.ids:
            record = archive.get(env_id)
            if record:
                examples.append(record)
            else:
                logger.warning(f"Environment {env_id} not found")
        
        if not examples:
            logger.error("None of the specified IDs were found")
            return
    else:
        # Get top environments by criteria
        trained = archive.get_trained(limit=50)
        
        if args.top_by == "success_rate":
            trained.sort(key=lambda r: r.success_rate or 0, reverse=True)
        elif args.top_by == "novelty":
            trained.sort(key=lambda r: r.novelty_score or 0, reverse=True)
        elif args.top_by == "difficulty":
            trained.sort(key=lambda r: r.difficulty_estimate or 0.5, reverse=True)
        else:  # combined
            def score_env(record):
                sr = record.success_rate or 0.5
                novelty = record.novelty_score or 0.5
                difficulty_bonus = 1.0 if 0.4 <= sr <= 0.8 else 0.5
                return (novelty * 0.6 + sr * 0.4) * difficulty_bonus
            trained.sort(key=score_env, reverse=True)
        
        examples = trained[:args.num]

    logger.info(f"Using {len(examples)} example environments:")
    for ex in examples:
        logger.info(f"  - {ex.id}: {ex.name} (success: {ex.success_rate:.1%})")

    # Format examples as ASCII
    ascii_examples = format_environment_examples(examples, include_metrics=True)

    # Build prompt
    prompt = build_generator_prompt(
        recent_envs=[],
        target_difficulty=args.difficulty,
        example_envs_ascii=ascii_examples,
    )

    logger.info(f"\nGenerating new environment (target: {args.difficulty})...")
    logger.info("=" * 60)

    # Generate
    llm = LLMClient()
    try:
        spec_dict = llm.generate_json(
            prompt=prompt,
            system_prompt=GENERATOR_SYSTEM_PROMPT,
            temperature=0.8,
        )
        
        logger.info("\n✓ Generation successful!")
        logger.info(f"Name: {spec_dict.get('name', 'unnamed')}")
        logger.info(f"Description: {spec_dict.get('description', '')}")
        logger.info(f"Size: {spec_dict.get('width', '?')}x{spec_dict.get('height', '?')}")
        
        # Print JSON
        print("\n" + "=" * 60)
        print("GENERATED SPECIFICATION")
        print("=" * 60)
        print(json.dumps(spec_dict, indent=2))
        print("=" * 60)
        
        # Validate if requested
        if args.validate:
            logger.info("\nValidating generated spec...")
            validator = SandboxedValidator()
            passed, result = validator.validate(json.dumps(spec_dict))
            
            if passed:
                logger.info("✓ Validation passed!")
            else:
                logger.error("✗ Validation failed:")
                for issue in result.get("issues", []):
                    logger.error(f"  - {issue}")
        
        # Save if requested
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(spec_dict, f, indent=2)
            logger.info(f"\n✓ Saved to {args.output}")
        
    except Exception as e:
        logger.error(f"✗ Generation failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
