"""Main orchestration loop for recursive environment generation.

This implements the OMNI-EPIC-style loop:
1. Generate environment spec via LLM
2. Validate the spec
3. If valid, train RL agent and measure learnability
4. Store results in archive
5. Use archive to guide next generation
6. Repeat
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from omni.archive import Archive, get_archive
from omni.config import Config, get_config, set_config
from omni.novelty import NoveltyTracker, compute_novelty
from omni.ollama_client import LLMClient, get_client
from omni.prompts import (
    CHALLENGE_CARDS,
    GENERATOR_SYSTEM_PROMPT,
    MUTATION_TYPES,
    build_generator_prompt,
    build_mutation_prompt,
    build_repair_prompt,
    format_environment_examples,
    select_behavioral_challenge,
    select_challenge_card,
    select_mutation_type,
    select_target_difficulty,
)
from omni.sandbox import SandboxedValidator
from omni.spec_schema import EXAMPLE_SPEC, GridworldSpec

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


class GenerationLoop:
    """Main loop for recursive environment generation."""

    def __init__(
        self,
        config: Config | None = None,
        archive: Archive | None = None,
        llm_client: LLMClient | None = None,
        use_ascii_examples: bool = True,
        num_ascii_examples: int = 3,
    ):
        """Initialize the generation loop.

        Args:
            config: Configuration object.
            archive: Archive for storing environments.
            llm_client: LLM client for generation.
            use_ascii_examples: Whether to include ASCII examples in prompts.
            num_ascii_examples: Number of ASCII examples to include.
        """
        self.config = config or get_config()
        self.archive = archive or get_archive()
        self.llm = llm_client or get_client()
        self.validator = SandboxedValidator(timeout=self.config.sandbox_timeout)
        self.novelty_tracker = NoveltyTracker(self.archive.get_all_specs())
        
        # ASCII examples settings
        self.use_ascii_examples = use_ascii_examples
        self.num_ascii_examples = num_ascii_examples

        # Challenge card tracking — remember recent cards to avoid repetition
        self._recent_card_ids: list[str] = []
        self._max_recent_cards = max(len(CHALLENGE_CARDS) // 2, 3)

        # Logging
        self.logs_dir = self.config.logs_dir
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        # Stats
        self.stats = {
            "iterations": 0,
            "successful": 0,
            "failed_validation": 0,
            "failed_training": 0,
            "repairs_attempted": 0,
            "repairs_successful": 0,
            "cards_used": {},  # card_id -> count
        }

    def _log_interaction(
        self,
        iteration: int,
        prompt: str,
        response: str,
        result: str,
    ) -> None:
        """Log an LLM interaction to file.

        Args:
            iteration: Current iteration number.
            prompt: The prompt sent.
            response: The response received.
            result: Success/failure result.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = self.logs_dir / f"iter_{iteration:04d}_{timestamp}.json"

        log_data = {
            "iteration": iteration,
            "timestamp": timestamp,
            "prompt": prompt,
            "response": response,
            "result": result,
        }

        with open(log_file, "w") as f:
            json.dump(log_data, f, indent=2)

    def _get_ascii_examples(self) -> str | None:
        """Get ASCII representations of top environments from archive.

        Returns:
            Formatted ASCII examples or None if not available.
        """
        if not self.use_ascii_examples:
            return None

        # Get top performing environments (mix of high success rate and high novelty)
        trained = self.archive.get_trained(limit=20)
        if not trained:
            return None

        # Sort by a combination of success rate and novelty
        def score_env(record):
            sr = record.success_rate or 0.5
            novelty = record.novelty_score or 0.5
            # Prefer medium difficulty (0.4-0.8 success rate) and high novelty
            difficulty_bonus = 1.0 if 0.4 <= sr <= 0.8 else 0.5
            return (novelty * 0.6 + sr * 0.4) * difficulty_bonus

        trained.sort(key=score_env, reverse=True)
        top_examples = trained[:self.num_ascii_examples]

        return format_environment_examples(top_examples, include_metrics=True)

    def _track_card(self, card_id: str) -> None:
        """Track a used challenge card to avoid repeats."""
        self._recent_card_ids.append(card_id)
        if len(self._recent_card_ids) > self._max_recent_cards:
            self._recent_card_ids.pop(0)
        self.stats["cards_used"][card_id] = self.stats["cards_used"].get(card_id, 0) + 1

    def generate_new_spec(self, iteration: int) -> dict | None:
        """Generate a completely new environment spec.

        Uses challenge cards for structural diversity, behavioral challenges
        for skill-oriented variety, and contrastive pressure to avoid
        repeating recent designs.

        Args:
            iteration: Current iteration number.

        Returns:
            Generated spec dict or None if failed.
        """
        # Get recent environments for contrastive diversity
        recent = self.archive.get_recent(limit=5, status="trained")
        recent_specs = [
            {"name": r.name, "description": r.description,
             "width": r.spec.get("width"), "height": r.spec.get("height")}
            for r in recent
        ]

        # Get recent success rates for difficulty targeting
        recent_difficulties = [r.success_rate for r in recent if r.success_rate is not None]
        target_difficulty = select_target_difficulty(recent_difficulties)

        # Select challenge card (avoids recent repeats)
        card = select_challenge_card(
            recent_card_ids=self._recent_card_ids,
            target_difficulty=target_difficulty,
        )
        self._track_card(card.id)

        # Select behavioral challenge overlay
        behavioral = select_behavioral_challenge()

        # Get ASCII examples from archive
        ascii_examples = self._get_ascii_examples()

        # Build prompt with all new features
        prompt = build_generator_prompt(
            recent_envs=recent_specs,
            target_difficulty=target_difficulty,
            example_envs_ascii=ascii_examples,
            challenge_card=card,
            behavioral_challenge=behavioral,
            recent_card_ids=self._recent_card_ids,
        )

        logger.info(
            f"Generating new environment: archetype={card.archetype}, "
            f"difficulty={target_difficulty}, behavioral={behavioral.get('name', 'none')}"
        )
        if ascii_examples:
            logger.info(f"Including {self.num_ascii_examples} ASCII examples in prompt")

        try:
            spec_dict = self.llm.generate_json(
                prompt=prompt,
                system_prompt=GENERATOR_SYSTEM_PROMPT,
                temperature=0.8,
            )
            self._log_interaction(
                iteration, prompt, json.dumps(spec_dict),
                f"generated_card={card.id}_behavioral={behavioral.get('id', 'none')}",
            )
            return spec_dict
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            self._log_interaction(iteration, prompt, str(e), "generation_failed")
            return None

    def mutate_spec(self, parent: Any, iteration: int) -> dict | None:
        """Generate a mutated version of an existing spec.

        Args:
            parent: Parent EnvironmentRecord.
            iteration: Current iteration number.

        Returns:
            Mutated spec dict or None if failed.
        """
        mutation_type = select_mutation_type(parent.success_rate)

        # Get ASCII examples from archive for inspiration
        ascii_examples = self._get_ascii_examples()

        prompt = build_mutation_prompt(
            parent_spec=parent.spec,
            mutation_type=mutation_type,
            parent_metrics=parent.training_metrics,
            example_envs_ascii=ascii_examples,
        )

        logger.info(f"Mutating '{parent.name}' with {mutation_type}")
        if ascii_examples:
            logger.info(f"Including {self.num_ascii_examples} ASCII examples in prompt")

        try:
            spec_dict = self.llm.generate_json(
                prompt=prompt,
                system_prompt=GENERATOR_SYSTEM_PROMPT,
                temperature=0.7,
            )
            self._log_interaction(iteration, prompt, json.dumps(spec_dict), f"mutated_{mutation_type}")
            return spec_dict
        except Exception as e:
            logger.error(f"Mutation failed: {e}")
            self._log_interaction(iteration, prompt, str(e), "mutation_failed")
            return None

    def repair_spec(
        self,
        spec: dict | str,
        errors: list[str],
        validation_step: str,
        iteration: int,
    ) -> dict | None:
        """Attempt to repair a failing spec.

        Args:
            spec: The failing spec.
            errors: List of error messages.
            validation_step: Which step failed.
            iteration: Current iteration number.

        Returns:
            Repaired spec dict or None if failed.
        """
        prompt = build_repair_prompt(spec, errors, validation_step)

        logger.info(f"Attempting repair for {len(errors)} errors")
        self.stats["repairs_attempted"] += 1

        try:
            spec_dict = self.llm.generate_json(
                prompt=prompt,
                system_prompt=GENERATOR_SYSTEM_PROMPT,
                temperature=0.5,  # Lower temperature for repairs
            )
            self._log_interaction(iteration, prompt, json.dumps(spec_dict), "repaired")
            return spec_dict
        except Exception as e:
            logger.error(f"Repair failed: {e}")
            self._log_interaction(iteration, prompt, str(e), "repair_failed")
            return None

    def validate_and_repair(
        self,
        spec: dict,
        iteration: int,
        max_repairs: int | None = None,
    ) -> tuple[bool, dict, dict]:
        """Validate a spec, attempting repairs if needed.

        Args:
            spec: The spec to validate.
            iteration: Current iteration number.
            max_repairs: Maximum repair attempts.

        Returns:
            Tuple of (passed, final_spec, validation_result).
        """
        max_repairs = max_repairs or self.config.max_repair_attempts
        current_spec = spec

        for attempt in range(max_repairs + 1):
            spec_json = json.dumps(current_spec)
            passed, result = self.validator.validate(spec_json)

            if passed:
                if attempt > 0:
                    self.stats["repairs_successful"] += 1
                return True, current_spec, result

            # Get errors for repair prompt
            errors = result.get("issues", ["Unknown validation error"])
            validation_step = "static" if result.get("sandbox_error") else "runtime"

            if attempt < max_repairs:
                logger.info(f"Validation failed (attempt {attempt + 1}), attempting repair...")
                repaired = self.repair_spec(current_spec, errors, validation_step, iteration)
                if repaired:
                    current_spec = repaired
                else:
                    break  # Repair generation failed
            else:
                logger.warning(f"Validation failed after {max_repairs} repair attempts")

        return False, current_spec, result

    def train_environment(self, spec: dict, env_id: str) -> tuple[bool, dict]:
        """Train an RL agent on the environment.

        Args:
            spec: The environment spec.
            env_id: The environment ID in archive.

        Returns:
            Tuple of (success, metrics).
        """
        spec_json = json.dumps(spec)

        logger.info(f"Training agent on environment {env_id}...")
        success, metrics = self.validator.train(
            spec_json,
            training_timesteps=self.config.training_timesteps,
            eval_episodes=self.config.eval_episodes,
        )

        if success:
            logger.info(
                f"Training complete: success_rate={metrics.get('success_rate', 0):.2%}, "
                f"mean_reward={metrics.get('mean_reward', 0):.3f}"
            )
        else:
            logger.error(f"Training failed: {metrics.get('error', 'Unknown error')}")

        return success, metrics

    def run_iteration(self, iteration: int) -> bool:
        """Run a single iteration of the loop.

        Args:
            iteration: Current iteration number.

        Returns:
            True if iteration produced a trained environment.
        """
        self.stats["iterations"] += 1

        # Decide: generate new or mutate existing
        trained_count = self.archive.count(status="trained")

        if trained_count < 3 or random.random() < 0.3:
            # Generate new environment
            spec = self.generate_new_spec(iteration)
            parent_id = None
        else:
            # Mutate existing environment
            candidates = self.archive.get_candidates_for_mutation(limit=5)
            if candidates:
                parent = random.choice(candidates)
                spec = self.mutate_spec(parent, iteration)
                parent_id = parent.id
            else:
                spec = self.generate_new_spec(iteration)
                parent_id = None

        if spec is None:
            logger.error("Failed to generate spec")
            return False

        # Check novelty
        novelty = self.novelty_tracker.score(spec)
        if novelty < self.config.novelty_threshold:
            logger.warning(f"Spec rejected for low novelty ({novelty:.3f})")
            return False

        # Validate (with repair attempts)
        passed, final_spec, val_result = self.validate_and_repair(spec, iteration)

        if not passed:
            self.stats["failed_validation"] += 1
            logger.warning("Spec failed validation")
            return False

        # Check for duplicate
        if self.archive.exists(final_spec):
            logger.warning("Spec already exists in archive")
            return False

        # Add to archive
        env_id = self.archive.add(final_spec, parent_id=parent_id, novelty_score=novelty)
        self.archive.update_validation(
            env_id,
            passed=True,
            issues=val_result.get("issues"),
            stats=val_result.get("stats"),
        )

        logger.info(f"Added environment {env_id}: {final_spec.get('name', 'unnamed')}")

        # Train
        train_success, metrics = self.train_environment(final_spec, env_id)

        if train_success:
            self.archive.update_training(env_id, metrics)
            self.novelty_tracker.add_spec(final_spec)
            self.stats["successful"] += 1
            return True
        else:
            self.stats["failed_training"] += 1
            return False

    def run(self, max_iterations: int | None = None) -> dict:
        """Run the generation loop.

        Args:
            max_iterations: Maximum iterations (default from config).

        Returns:
            Final statistics dictionary.
        """
        max_iterations = max_iterations or self.config.max_iterations

        logger.info("=" * 60)
        logger.info("OMNI Environment Generation Loop")
        logger.info("=" * 60)
        logger.info(f"Model:        {self.config.ollama_model}")
        logger.info(f"API URL:      {self.config.ollama_base_url}")
        logger.info(f"API Key:      {'[SET]' if self.config.openai_api_key else '[NOT SET]'}")
        logger.info(f"Timeout:      {self.config.ollama_timeout}s")
        logger.info(f"Iterations:   {max_iterations}")
        logger.info(f"Train Steps:  {self.config.training_timesteps}")
        logger.info(f"Archive:      {self.config.archive_path}")
        logger.info("=" * 60)
        logger.info(f"Archive contains {self.archive.count()} environments")

        # Seed archive with example if empty
        if self.archive.count() == 0:
            logger.info("Seeding archive with example environment...")
            self._seed_archive()

        for i in range(max_iterations):
            logger.info(f"\n=== Iteration {i + 1}/{max_iterations} ===")

            try:
                success = self.run_iteration(i)
                if success:
                    logger.info(f"Iteration {i + 1} successful")
                else:
                    logger.info(f"Iteration {i + 1} did not produce a trained environment")
            except Exception as e:
                logger.error(f"Iteration {i + 1} failed with error: {e}")
                import traceback
                traceback.print_exc()

            # Print progress
            if (i + 1) % 5 == 0:
                self._print_progress()

        logger.info("\n=== Generation Loop Complete ===")
        self._print_final_summary()

        return self.stats

    def _seed_archive(self) -> None:
        """Seed the archive with the example environment."""
        spec = EXAMPLE_SPEC.to_dict()
        spec_json = json.dumps(spec)

        # Add to archive
        env_id = self.archive.add(spec, novelty_score=1.0)
        self.archive.update_validation(env_id, passed=True)

        # Train
        success, metrics = self.validator.train(spec_json)
        if success:
            self.archive.update_training(env_id, metrics)
            self.novelty_tracker.add_spec(spec)
            logger.info(f"Seed environment trained: success_rate={metrics.get('success_rate', 0):.2%}")

    def _print_progress(self) -> None:
        """Print current progress."""
        summary = self.archive.get_summary()
        logger.info(
            f"Progress: {summary['trained']} trained, "
            f"{summary['failed']} failed, "
            f"avg_novelty={summary.get('avg_novelty', 0) or 0:.3f}, "
            f"avg_difficulty={summary.get('avg_difficulty', 0) or 0:.3f}"
        )

    def _print_final_summary(self) -> None:
        """Print final summary."""
        summary = self.archive.get_summary()

        print("\n" + "=" * 50)
        print("GENERATION LOOP SUMMARY")
        print("=" * 50)
        print(f"Total iterations: {self.stats['iterations']}")
        print(f"Successful: {self.stats['successful']}")
        print(f"Failed validation: {self.stats['failed_validation']}")
        print(f"Failed training: {self.stats['failed_training']}")
        print(f"Repairs attempted: {self.stats['repairs_attempted']}")
        print(f"Repairs successful: {self.stats['repairs_successful']}")
        print()
        print(f"Archive total: {summary['total']}")
        print(f"Archive trained: {summary['trained']}")
        print(f"Average novelty: {summary.get('avg_novelty', 0) or 0:.3f}")
        print(f"Average difficulty: {summary.get('avg_difficulty', 0) or 0:.3f}")

        # Print challenge card usage
        cards_used = self.stats.get("cards_used", {})
        if cards_used:
            print()
            print("Challenge cards used:")
            for card_id, count in sorted(cards_used.items(), key=lambda x: -x[1]):
                card_name = next((c.archetype for c in CHALLENGE_CARDS if c.id == card_id), card_id)
                print(f"  {card_name}: {count}")

        print("=" * 50)


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="OMNI-EPIC-style recursive environment generation"
    )
    parser.add_argument(
        "-n", "--iterations",
        type=int,
        default=None,
        help="Number of iterations (default: from config)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Ollama model name",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Ollama base URL",
    )
    parser.add_argument(
        "--archive",
        type=str,
        default=None,
        help="Path to archive database",
    )
    parser.add_argument(
        "--training-steps",
        type=int,
        default=None,
        help="Training timesteps per environment",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose logging",
    )
    parser.add_argument(
        "--no-ascii-examples",
        action="store_true",
        help="Disable including ASCII examples in prompts",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=3,
        help="Number of ASCII examples to include in prompts (default: 3)",
    )

    args = parser.parse_args()

    # Set up logging
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Configure
    config = Config.from_env()
    if args.model:
        config.ollama_model = args.model
    if args.base_url:
        config.ollama_base_url = args.base_url
    if args.archive:
        config.archive_path = Path(args.archive)
    if args.training_steps:
        config.training_timesteps = args.training_steps

    set_config(config)

    # Run loop
    loop = GenerationLoop(
        config=config,
        use_ascii_examples=not args.no_ascii_examples,
        num_ascii_examples=args.num_examples,
    )
    loop.run(max_iterations=args.iterations)


if __name__ == "__main__":
    main()
