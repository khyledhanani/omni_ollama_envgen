"""Prompt templates for environment generation and repair.

Provides structured prompts for:
- Generator: Creates new environment specs using challenge cards + spatial reasoning
- Mutator: Creates variations of existing specs
- Repair: Fixes invalid specs based on error feedback
- Critic: Evaluates spec quality and difficulty

Tier 1 features:
- Structural archetype challenge cards
- Think-then-build spatial reasoning
- Forced egocentric observation for large grids

Tier 2 features:
- Contrastive diversity pressure
- Behavioral / skill-oriented prompt components
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from omni.config import get_config
from omni.spec_schema import get_example_json, get_key_door_example_json, get_schema_description


# ---------------------------------------------------------------------------
# ASCII rendering (unchanged)
# ---------------------------------------------------------------------------

CELL_CHARS = {
    0: "·",   # Empty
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


def render_spec_as_ascii(spec: dict) -> str:
    """Render an environment spec as ASCII text."""
    from omni.compiler import compile_from_dict

    try:
        env = compile_from_dict(spec)
        env.reset(seed=42)
        obs = env._get_full_grid_observation()

        lines = []
        lines.append("┌" + "─" * (env.width * 2 + 1) + "┐")

        for y in range(env.height):
            row = "│ "
            for x in range(env.width):
                cell = obs[y, x]
                char = CELL_CHARS.get(cell, "?")
                row += char + " "
            row += "│"
            lines.append(row)

        lines.append("└" + "─" * (env.width * 2 + 1) + "┘")
        lines.append("(A=Agent X=Goal W=Wall H=Hazard O=Obstacle r/b/g/y=Keys R/B/G/Y=Doors)")

        return "\n".join(lines)
    except Exception as e:
        return f"[Could not render: {e}]"


def format_environment_examples(records: list, include_metrics: bool = True) -> str:
    """Format environment records as ASCII examples with metadata."""
    if not records:
        return ""

    parts = []
    for i, record in enumerate(records, 1):
        parts.append(f"--- Example {i}: {record.name} ---")
        parts.append(f"Description: {record.description}")
        parts.append(f"Size: {record.spec.get('width', '?')}x{record.spec.get('height', '?')}")

        if include_metrics and record.training_metrics:
            sr = record.training_metrics.get("success_rate", 0)
            parts.append(f"Success Rate: {sr:.1%}")
            parts.append(f"Mean Reward: {record.training_metrics.get('mean_reward', 0):.3f}")

        parts.append("")
        parts.append(render_spec_as_ascii(record.spec))
        parts.append("")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Challenge Cards — structural archetypes
# ---------------------------------------------------------------------------

@dataclass
class ChallengeCard:
    """A structural archetype that defines what kind of maze to generate."""

    id: str
    archetype: str
    description: str
    layout_instructions: str
    min_size: int
    preferred_size: int
    max_size: int
    required_mechanics: list[str] = field(default_factory=list)
    optional_mechanics: list[str] = field(default_factory=list)
    wall_density_hint: str = "medium"  # low / medium / high
    difficulty_band: str = "medium"  # easy / medium / hard / very_hard


CHALLENGE_CARDS: list[ChallengeCard] = [
    ChallengeCard(
        id="spiral",
        archetype="Spiral Maze",
        description="Walls form a spiral from the outer edge inward. The agent enters from the outside and must follow the spiral path to reach the goal at the center.",
        layout_instructions=(
            "1. Start by placing walls along the top edge from left to right, leaving a gap at the start.\n"
            "2. Continue walls down the right side, along the bottom, up the left side, forming a spiral.\n"
            "3. Each ring of the spiral should leave a 1-tile-wide corridor.\n"
            "4. Place the goal at the innermost point of the spiral.\n"
            "5. Place the agent at the entrance (the gap in the outermost wall).\n"
            "6. The path should have only ONE route — no shortcuts through the spiral."
        ),
        min_size=12,
        preferred_size=20,
        max_size=28,
        required_mechanics=["wall"],
        optional_mechanics=["hazard"],
        wall_density_hint="high",
        difficulty_band="hard",
    ),
    ChallengeCard(
        id="room_corridor",
        archetype="Room and Corridor",
        description="The grid is divided into distinct rectangular rooms connected by narrow 1-tile corridors. Keys are placed in rooms, doors block corridors between rooms.",
        layout_instructions=(
            "1. Divide the grid into 4-9 rectangular rooms using wall lines.\n"
            "2. Each room should be at least 3x3 of open interior space.\n"
            "3. Connect adjacent rooms with a single-tile-wide corridor (gap in the wall).\n"
            "4. Place colored doors in some corridors, with matching keys in different rooms.\n"
            "5. The agent must visit specific rooms to collect keys before reaching the goal.\n"
            "6. Ensure every room is reachable — no completely isolated rooms."
        ),
        min_size=12,
        preferred_size=18,
        max_size=25,
        required_mechanics=["wall", "key", "door"],
        optional_mechanics=["hazard", "moving_obstacle"],
        wall_density_hint="high",
        difficulty_band="medium",
    ),
    ChallengeCard(
        id="concentric_rings",
        archetype="Concentric Rings",
        description="Multiple rectangular rings of walls nested inside each other. Each ring has a gap on a different side, so the agent must circle around each ring to find the gap and penetrate inward to the goal at the center.",
        layout_instructions=(
            "1. Create 2-4 concentric rectangular rings of walls.\n"
            "2. Each ring should have exactly ONE gap (1-2 tiles wide).\n"
            "3. Place each gap on a DIFFERENT side (e.g., ring 1 gap on north, ring 2 on east).\n"
            "4. The agent starts outside all rings.\n"
            "5. The goal is inside the innermost ring.\n"
            "6. The agent must navigate around each ring to find the gap and enter."
        ),
        min_size=12,
        preferred_size=20,
        max_size=28,
        required_mechanics=["wall"],
        optional_mechanics=["key", "door", "moving_obstacle"],
        wall_density_hint="medium",
        difficulty_band="medium",
    ),
    ChallengeCard(
        id="branching_paths",
        archetype="Branching Decision Tree",
        description="A maze with binary branching — at each fork, the agent chooses left or right. Only one sequence of choices leads to the goal; others lead to dead ends or hazards.",
        layout_instructions=(
            "1. Start with a corridor from the agent's start position.\n"
            "2. At 2-4 points, the corridor forks into left and right branches.\n"
            "3. Each branch either leads to another fork, a dead end, or the goal.\n"
            "4. Exactly ONE path through all forks leads to the goal.\n"
            "5. Place hazards at the ends of wrong branches (dead ends).\n"
            "6. Build walls to create clearly separated corridors for each branch."
        ),
        min_size=10,
        preferred_size=15,
        max_size=22,
        required_mechanics=["wall", "hazard"],
        optional_mechanics=["key", "door"],
        wall_density_hint="high",
        difficulty_band="hard",
    ),
    ChallengeCard(
        id="gauntlet",
        archetype="The Gauntlet",
        description="A long, narrow arena with sequential challenge sections. The agent runs a gauntlet of different obstacles: a wall maze section, then a hazard field, then a moving-obstacle timing section, then the goal.",
        layout_instructions=(
            "1. Make the grid rectangular — wider than tall (or use full square but with horizontal sections).\n"
            "2. Divide the grid into 3-4 horizontal sections separated by wall lines with gaps.\n"
            "3. Section 1: A wall maze with turns and dead ends.\n"
            "4. Section 2: An open area with scattered hazard tiles the agent must weave through.\n"
            "5. Section 3: A corridor with moving obstacles that patrol left-right or up-down.\n"
            "6. Place the goal at the far end after the last section.\n"
            "7. Agent starts at the near end before section 1."
        ),
        min_size=12,
        preferred_size=20,
        max_size=30,
        required_mechanics=["wall", "hazard", "moving_obstacle"],
        optional_mechanics=["key", "door"],
        wall_density_hint="medium",
        difficulty_band="hard",
    ),
    ChallengeCard(
        id="stealth_corridors",
        archetype="Stealth Corridors",
        description="Open corridors patrolled by multiple moving obstacles. The agent must time its movements to pass through chokepoints without being hit. The walls create corridors but the real challenge is timing.",
        layout_instructions=(
            "1. Create 2-4 long parallel corridors using walls.\n"
            "2. Place moving obstacles in the corridors — each patrols horizontally or vertically.\n"
            "3. Create 1-tile chokepoints where the agent MUST cross a patrolled corridor.\n"
            "4. Space the chokepoints so the agent must wait for obstacles to pass.\n"
            "5. Place the goal behind the last patrolled corridor.\n"
            "6. Keep non-corridor areas mostly open for the agent to wait safely."
        ),
        min_size=10,
        preferred_size=15,
        max_size=22,
        required_mechanics=["wall", "moving_obstacle"],
        optional_mechanics=["hazard"],
        wall_density_hint="medium",
        difficulty_band="medium",
    ),
    ChallengeCard(
        id="puzzle_box",
        archetype="Nested Puzzle Box",
        description="Nested key-door puzzles. The agent must solve the outer puzzle (find key A, open door A) to access the area containing key B, which opens door B to access key C, and so on until the goal is reached.",
        layout_instructions=(
            "1. Create 2-3 nested 'layers' using walls and colored doors.\n"
            "2. Layer 1 (outermost): A wall barrier with a door (e.g., red). The red key is accessible from the start area.\n"
            "3. Layer 2: Behind door 1, another wall barrier with a door (e.g., blue). The blue key is in this area.\n"
            "4. Layer 3 (optional): Behind door 2, another barrier with a door (e.g., green). Green key in this area.\n"
            "5. The goal is behind the innermost door.\n"
            "6. Keys must be placed so the agent solves layers in order: outer first, then inner."
        ),
        min_size=10,
        preferred_size=15,
        max_size=22,
        required_mechanics=["wall", "key", "door"],
        optional_mechanics=[],
        wall_density_hint="medium",
        difficulty_band="hard",
    ),
    ChallengeCard(
        id="open_arena",
        archetype="Open Arena with Traps",
        description="A large open area with scattered hazard tiles and moving obstacles. The goal is visible and close but surrounded by danger. The agent must pick a safe path through the minefield.",
        layout_instructions=(
            "1. Use very few walls — the arena is mostly open.\n"
            "2. Scatter 8-15 hazard tiles across the grid, creating a minefield pattern.\n"
            "3. Place 1-3 moving obstacles that patrol through the open space.\n"
            "4. Place the goal on the opposite side of the grid from the agent.\n"
            "5. Ensure at least one safe path exists through the hazards (no row is fully blocked).\n"
            "6. The challenge is navigation precision, not maze-solving."
        ),
        min_size=10,
        preferred_size=18,
        max_size=25,
        required_mechanics=["hazard", "moving_obstacle"],
        optional_mechanics=["wall"],
        wall_density_hint="low",
        difficulty_band="medium",
    ),
    ChallengeCard(
        id="symmetric_mirror",
        archetype="Symmetric Mirror Maze",
        description="A maze that is symmetric along the vertical axis. The agent starts on the left half and the goal is on the right half. A bottleneck at the center axis forces the agent through a specific crossing point.",
        layout_instructions=(
            "1. Design the LEFT half of the maze with walls forming corridors.\n"
            "2. Mirror the wall pattern on the RIGHT half.\n"
            "3. Create a wall barrier along the vertical center axis.\n"
            "4. Place exactly ONE gap (1-2 tiles wide) in the center barrier — the bottleneck.\n"
            "5. The agent starts in the left half, the goal is in the right half.\n"
            "6. Both halves should have interesting navigation but the critical challenge is reaching the bottleneck."
        ),
        min_size=10,
        preferred_size=16,
        max_size=24,
        required_mechanics=["wall"],
        optional_mechanics=["key", "door", "hazard"],
        wall_density_hint="medium",
        difficulty_band="medium",
    ),
    ChallengeCard(
        id="island_hopping",
        archetype="Island Hopping",
        description="The grid is divided into 'islands' of safe open space surrounded by hazard tiles. Narrow safe bridges (1-tile wide) connect islands. The agent must hop between islands to reach the goal.",
        layout_instructions=(
            "1. Create 3-5 rectangular open areas (islands) scattered across the grid.\n"
            "2. Fill the spaces between islands with hazard tiles.\n"
            "3. Connect each pair of adjacent islands with a 1-tile-wide safe bridge (no hazard).\n"
            "4. Ensure the islands and bridges form a connected graph.\n"
            "5. Place the agent on one island and the goal on a distant island.\n"
            "6. Use walls sparingly — the hazard tiles are the main obstacle."
        ),
        min_size=12,
        preferred_size=18,
        max_size=25,
        required_mechanics=["hazard"],
        optional_mechanics=["key", "door", "moving_obstacle"],
        wall_density_hint="low",
        difficulty_band="hard",
    ),
    ChallengeCard(
        id="winding_river",
        archetype="Winding River",
        description="A river of hazard tiles winds across the grid. The agent must find crossing points (bridges) to get from one side to the other. Bridges may be guarded by moving obstacles.",
        layout_instructions=(
            "1. Create a winding band of hazard tiles (2-3 tiles wide) that crosses the grid diagonally or in an S-shape.\n"
            "2. The hazard river should divide the grid into two sides.\n"
            "3. Place 2-3 'bridges' across the river — 1-tile-wide gaps in the hazard band.\n"
            "4. Optionally guard bridges with moving obstacles.\n"
            "5. Agent starts on one side, goal on the other.\n"
            "6. Use walls on each side to create corridors leading to the bridge locations."
        ),
        min_size=12,
        preferred_size=18,
        max_size=25,
        required_mechanics=["hazard", "wall"],
        optional_mechanics=["moving_obstacle", "key", "door"],
        wall_density_hint="medium",
        difficulty_band="medium",
    ),
    ChallengeCard(
        id="dense_labyrinth",
        archetype="Dense Labyrinth",
        description="A classic dense labyrinth with many walls forming narrow corridors. Lots of dead ends. Requires systematic exploration. The grid should feel packed with walls — roughly 40-50% wall density.",
        layout_instructions=(
            "1. Fill the grid densely with walls, leaving narrow 1-tile-wide corridors.\n"
            "2. Create many dead-end branches to confuse exploration.\n"
            "3. There should be ONE correct path from agent to goal, but many wrong turns.\n"
            "4. Place walls in a grid-like pattern with selective gaps to create corridors.\n"
            "5. The goal should be in a corner or dead-end that requires navigating most of the maze.\n"
            "6. Aim for high wall count — this should feel like a dense, complex labyrinth."
        ),
        min_size=10,
        preferred_size=18,
        max_size=28,
        required_mechanics=["wall"],
        optional_mechanics=["hazard", "key", "door"],
        wall_density_hint="high",
        difficulty_band="hard",
    ),
]


def select_challenge_card(
    recent_card_ids: list[str] | None = None,
    target_difficulty: str | None = None,
) -> ChallengeCard:
    """Select a challenge card, avoiding recent repeats.

    Args:
        recent_card_ids: IDs of recently used cards to avoid.
        target_difficulty: Optional difficulty filter.

    Returns:
        A ChallengeCard.
    """
    candidates = list(CHALLENGE_CARDS)

    # Filter out recently used cards
    if recent_card_ids:
        candidates = [c for c in candidates if c.id not in recent_card_ids]
        if not candidates:
            candidates = list(CHALLENGE_CARDS)  # Reset if all used

    # Optionally filter by difficulty
    if target_difficulty:
        difficulty_match = [c for c in candidates if c.difficulty_band == target_difficulty]
        if difficulty_match:
            candidates = difficulty_match

    return random.choice(candidates)


# ---------------------------------------------------------------------------
# Behavioral challenges — skill-oriented overlays
# ---------------------------------------------------------------------------

BEHAVIORAL_CHALLENGES: list[dict[str, str]] = [
    {
        "id": "patience",
        "name": "Timing & Patience",
        "instruction": (
            "BEHAVIORAL FOCUS: The agent must learn PATIENCE. Include at least one chokepoint "
            "where a moving obstacle patrols back and forth. The agent must wait for the right "
            "moment to pass. Make the rest of the path straightforward so the bottleneck is timing."
        ),
    },
    {
        "id": "backtracking",
        "name": "Backtracking",
        "instruction": (
            "BEHAVIORAL FOCUS: The agent must learn to BACKTRACK. Include 2-3 tempting dead-end "
            "paths that look promising but are blocked. The correct path should be less obvious. "
            "The agent must explore, hit dead ends, turn around, and try another route."
        ),
    },
    {
        "id": "ordered_collection",
        "name": "Ordered Key Collection",
        "instruction": (
            "BEHAVIORAL FOCUS: The agent must learn SEQUENTIAL PLANNING. Place 2-3 colored "
            "key-door pairs so the agent must collect keys in a specific order: key A unlocks "
            "the path to key B, key B unlocks the path to the goal. The agent cannot skip ahead."
        ),
    },
    {
        "id": "risk_reward",
        "name": "Risk vs. Safety Tradeoff",
        "instruction": (
            "BEHAVIORAL FOCUS: Create TWO distinct paths to the goal. Path A is SHORT but lined "
            "with hazard tiles (risky). Path B is LONG but completely safe. The step penalty and "
            "hazard penalty should make both strategies roughly equally rewarding. The agent must "
            "learn to evaluate risk."
        ),
    },
    {
        "id": "exploration",
        "name": "Deep Exploration",
        "instruction": (
            "BEHAVIORAL FOCUS: The agent must learn DEEP EXPLORATION. Place the goal in a hidden "
            "corner behind many turns, far from the start. Avoid placing the goal in obvious "
            "positions (corners, center). The agent succeeds only by systematically exploring "
            "the full environment."
        ),
    },
    {
        "id": "none",
        "name": "No special behavioral focus",
        "instruction": "",
    },
]


def select_behavioral_challenge() -> dict[str, str]:
    """Select a behavioral challenge overlay (or none)."""
    # 60% chance of a behavioral overlay, 40% no overlay
    if random.random() < 0.4:
        return {"id": "none", "name": "No special behavioral focus", "instruction": ""}
    return random.choice([b for b in BEHAVIORAL_CHALLENGES if b["id"] != "none"])


# ---------------------------------------------------------------------------
# System prompt (Tier 1: think-then-build)
# ---------------------------------------------------------------------------

GENERATOR_SYSTEM_PROMPT = """You are an expert gridworld environment designer for reinforcement learning research.
You design structurally diverse, solvable gridworld environments as JSON specifications.

YOUR DESIGN PROCESS — follow this every time:
1. UNDERSTAND the structural archetype you've been asked to build.
2. PLAN the critical path: mentally trace a walkable route from agent_start to goal.
   How many turns? How many steps? Where are the chokepoints?
3. PLACE WALLS to create the archetype's structure AROUND the critical path.
   Walls define corridors, rooms, and barriers — they must NOT block the critical path.
4. ADD MECHANICS: keys, doors, hazards, moving obstacles as specified.
5. VERIFY before outputting: walk the path again in your mind.
   - Can the agent actually reach the goal? Is there at least one unblocked path?
   - Are all key-door color pairs matched?
   - Are all positions within grid bounds (0 <= x < width, 0 <= y < height)?
   - Is the agent start NOT on a wall?

HARD RULES:
1. Output ONLY valid JSON — no markdown, no explanations, no code blocks, no comments.
2. Follow the schema EXACTLY — all required fields must be present.
3. All positions must be within grid bounds: 0 <= x < width, 0 <= y < height.
4. At least one goal entity is required.
5. No two entities at the same position.
6. Agent start must not be on a wall.
7. Every door must have a reachable matching key.
8. The environment MUST be solvable — there must exist a valid path from agent to goal.
"""


# ---------------------------------------------------------------------------
# Contrastive diversity helpers
# ---------------------------------------------------------------------------

DIVERSITY_DIMENSIONS = [
    "layout_archetype",
    "primary_mechanic",
    "grid_size",
    "observation_mode",
    "wall_density",
]


def build_contrastive_section(
    recent_envs: list[dict] | None = None,
    example_envs_ascii: str | None = None,
) -> str:
    """Build contrastive diversity pressure section.

    Shows recent environments and demands structural differences.
    """
    if not recent_envs and not example_envs_ascii:
        return ""

    parts = [
        "",
        "=== DIVERSITY REQUIREMENT ===",
        "Your environment MUST differ from recent environments in at least 2 of these dimensions:",
        "  1. Layout archetype (spiral vs rooms vs branching vs open arena etc.)",
        "  2. Primary mechanic (walls-only vs key-door vs hazards vs moving obstacles)",
        "  3. Grid size (small 5-10 vs medium 12-18 vs large 20-30)",
        "  4. Observation mode (full_grid vs egocentric)",
        "  5. Wall density (sparse open area vs dense labyrinth)",
    ]

    if example_envs_ascii:
        parts.extend([
            "",
            "RECENT ENVIRONMENTS (you must be different from these):",
            "",
            example_envs_ascii,
        ])
    elif recent_envs:
        parts.append("")
        for env in recent_envs[:5]:
            name = env.get("name", "unknown")
            desc = env.get("description", "")
            w = env.get("width", "?")
            h = env.get("height", "?")
            parts.append(f"- {name} ({w}x{h}): {desc}")

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Generator prompt builder (major rewrite)
# ---------------------------------------------------------------------------

def build_generator_prompt(
    recent_envs: list[dict] | None = None,
    target_difficulty: str = "medium",
    mutation_hints: list[str] | None = None,
    example_envs_ascii: str | None = None,
    challenge_card: ChallengeCard | None = None,
    behavioral_challenge: dict[str, str] | None = None,
    recent_card_ids: list[str] | None = None,
) -> str:
    """Build a prompt for generating a new environment spec.

    This prompt uses:
    - A challenge card (structural archetype) for diversity
    - Think-then-build spatial reasoning (in system prompt)
    - Forced egocentric observation for large grids
    - Contrastive diversity pressure
    - Optional behavioral challenge overlay

    Args:
        recent_envs: List of recent environment summaries to avoid duplicates.
        target_difficulty: Target difficulty band (easy/medium/hard/very_hard).
        mutation_hints: Optional hints for what mechanics to include.
        example_envs_ascii: Optional ASCII representations of example environments.
        challenge_card: Specific card to use (auto-selected if None).
        behavioral_challenge: Specific behavioral overlay (auto-selected if None).
        recent_card_ids: IDs of recently used challenge cards.

    Returns:
        The formatted prompt string.
    """
    config = get_config()
    schema_desc = get_schema_description()
    example_json = get_example_json()

    # Select challenge card if not provided
    if challenge_card is None:
        challenge_card = select_challenge_card(
            recent_card_ids=recent_card_ids,
            target_difficulty=target_difficulty,
        )

    # Select behavioral challenge if not provided
    if behavioral_challenge is None:
        behavioral_challenge = select_behavioral_challenge()

    # Determine grid size range from the card
    card_min = max(challenge_card.min_size, config.min_grid_size)
    card_max = min(challenge_card.max_size, config.max_grid_size)
    card_preferred = min(challenge_card.preferred_size, config.max_grid_size)

    # For large grids (>15), force egocentric observation
    force_egocentric = card_preferred > 15

    prompt_parts = [
        f"=== STRUCTURAL ARCHETYPE: {challenge_card.archetype} ===",
        f"Description: {challenge_card.description}",
        "",
        "=== LAYOUT INSTRUCTIONS ===",
        "Follow these step-by-step to build the environment:",
        challenge_card.layout_instructions,
        "",
        "=== SCHEMA ===",
        schema_desc,
        "",
        "=== CONSTRAINTS ===",
        f"- Grid size for this archetype: {card_min}x{card_min} to {card_max}x{card_max} (prefer ~{card_preferred}x{card_preferred})",
        f"- Maximum entities: {config.max_entities}",
        f"- Maximum episode steps: {config.max_episode_steps}",
        f"- Wall density: {challenge_card.wall_density_hint}",
    ]

    # Required and optional mechanics
    if challenge_card.required_mechanics:
        prompt_parts.append(f"- REQUIRED entity types: {', '.join(challenge_card.required_mechanics)}")
    if challenge_card.optional_mechanics:
        prompt_parts.append(f"- OPTIONAL entity types (include 0 or more): {', '.join(challenge_card.optional_mechanics)}")

    # Force egocentric for large grids
    if force_egocentric:
        prompt_parts.extend([
            "",
            "=== OBSERVATION MODE (REQUIRED FOR LARGE GRIDS) ===",
            "Because this grid is larger than 15x15, you MUST set:",
            '  "observation_type": "egocentric"',
            '  "egocentric_radius": 3',
            "This gives the agent a local 7x7 view around itself.",
        ])

    # Target difficulty
    prompt_parts.extend([
        "",
        "=== TARGET DIFFICULTY ===",
        f"Aim for {target_difficulty} difficulty:",
    ])

    if target_difficulty == "easy":
        prompt_parts.extend([
            "- Small to medium grid (5-10)",
            "- Short, mostly direct path to goal with few dead ends",
            "- Few obstacles, no complex key-door sequences",
            "- Expected success rate after RL training: 70-100%",
        ])
    elif target_difficulty == "medium":
        prompt_parts.extend([
            "- Medium grid (10-18)",
            "- Moderate path length with some turns and dead ends",
            "- 1-2 mechanics (keys+doors, or hazards, or moving obstacles)",
            "- Expected success rate after RL training: 40-70%",
        ])
    elif target_difficulty == "hard":
        prompt_parts.extend([
            "- Medium to large grid (15-25)",
            "- Long path with many turns, dead ends, and chokepoints",
            "- 2-3 mechanics combined (key-door + hazards + moving obstacles)",
            "- Expected success rate after RL training: 15-40%",
        ])
    else:  # very_hard
        prompt_parts.extend([
            "- Large grid (20-30)",
            "- Very long, complex path requiring multiple skills",
            "- All mechanics combined: keys, doors, hazards, moving obstacles",
            "- Expected success rate after RL training: 5-20%",
        ])

    # Behavioral challenge overlay
    if behavioral_challenge and behavioral_challenge.get("instruction"):
        prompt_parts.extend([
            "",
            f"=== BEHAVIORAL CHALLENGE: {behavioral_challenge['name']} ===",
            behavioral_challenge["instruction"],
        ])

    # Optional mutation hints
    if mutation_hints:
        prompt_parts.extend([
            "",
            "=== ADDITIONAL MECHANICS TO INCLUDE ===",
        ])
        for hint in mutation_hints:
            prompt_parts.append(f"- {hint}")

    # Contrastive diversity pressure
    contrastive = build_contrastive_section(recent_envs, example_envs_ascii)
    if contrastive:
        prompt_parts.append(contrastive)

    # Example output
    prompt_parts.extend([
        "",
        "=== EXAMPLE OUTPUT FORMAT ===",
        "(Your environment should be more complex than this simple example)",
        example_json,
        "",
        "=== SPATIAL VERIFICATION CHECKLIST ===",
        "Before outputting, verify in your mind:",
        "[ ] I can trace a walkable path from agent_start to the goal",
        "[ ] No wall blocks the only path to the goal",
        "[ ] Every door has a reachable key of the same color",
        "[ ] All positions are within bounds (0 <= x < width, 0 <= y < height)",
        "[ ] Agent start is not on a wall tile",
        "[ ] The layout matches the requested archetype",
        "",
        "=== YOUR TASK ===",
        f"Design a {challenge_card.archetype} gridworld environment.",
        "Output ONLY the JSON object, nothing else.",
    ])

    return "\n".join(prompt_parts)


# ---------------------------------------------------------------------------
# Mutation prompt builder (updated for larger grids)
# ---------------------------------------------------------------------------

MUTATION_TYPES = [
    "add_walls",
    "add_key_door",
    "add_hazard",
    "add_moving_obstacle",
    "increase_size",
    "partial_observability",
    "add_second_goal",
    "increase_difficulty",
    "decrease_difficulty",
    "change_archetype",
    "scale_up",
]


def build_mutation_prompt(
    parent_spec: dict,
    mutation_type: str,
    parent_metrics: dict | None = None,
    example_envs_ascii: str | None = None,
) -> str:
    """Build a prompt to mutate an existing environment.

    Args:
        parent_spec: The parent environment spec to mutate.
        mutation_type: Type of mutation to apply.
        parent_metrics: Optional metrics from the parent (success rate, etc.)
        example_envs_ascii: Optional ASCII representations of example environments.

    Returns:
        The formatted prompt string.
    """
    import json

    config = get_config()
    schema_desc = get_schema_description()

    parent_width = parent_spec.get("width", 10)
    parent_height = parent_spec.get("height", 10)
    is_large = max(parent_width, parent_height) > 15

    prompt_parts = [
        "Modify the following gridworld environment to create a new, structurally different variant.",
        "",
        "=== SCHEMA ===",
        schema_desc,
        "",
        "=== PARENT ENVIRONMENT ===",
        json.dumps(parent_spec, indent=2),
    ]

    if parent_metrics:
        prompt_parts.extend([
            "",
            "=== PARENT PERFORMANCE ===",
            f"- Success rate: {parent_metrics.get('success_rate', 'unknown')}",
            f"- Mean reward: {parent_metrics.get('mean_reward', 'unknown')}",
        ])

    prompt_parts.extend([
        "",
        "=== MUTATION TYPE ===",
        f"Apply this mutation: {mutation_type}",
        "",
        "Mutation type explanations:",
    ])

    mutation_explanations = {
        "add_walls": "Add 3-10 new walls to make navigation more complex. Create new dead-ends or bottlenecks.",
        "add_key_door": "Add a key-door pair that blocks access to part of the grid. The agent must detour to get the key.",
        "add_hazard": "Add 2-5 hazard tiles near the critical path. The agent must navigate carefully to avoid them.",
        "add_moving_obstacle": "Add 1-2 moving obstacles that patrol corridors. The agent must time its movement.",
        "increase_size": "Increase grid size by 3-5 in each dimension. Spread existing entities out and add new walls to fill the extra space. Keep the structure coherent.",
        "partial_observability": "Change observation_type to 'egocentric' with radius 3. This makes the agent navigate with limited vision.",
        "add_second_goal": "Add a second goal at a distant location. This creates an exploration challenge.",
        "increase_difficulty": "Make the environment significantly harder: add more walls, longer paths, more obstacles, or a key-door sequence.",
        "decrease_difficulty": "Make the environment easier: remove some walls, shorten the path, remove hazards, or simplify key-door requirements.",
        "change_archetype": "Fundamentally restructure the wall layout. If it's a corridor maze, turn it into rooms. If it's rooms, turn it into a spiral. Keep the same size but change the spatial structure.",
        "scale_up": f"Double the grid size (up to {config.max_grid_size}x{config.max_grid_size}). Scale up the existing structure: wider corridors, more rooms, longer paths. Add egocentric observation if the new size exceeds 15x15.",
    }

    prompt_parts.append(f"'{mutation_type}': {mutation_explanations.get(mutation_type, 'Apply the specified change')}")

    if example_envs_ascii:
        prompt_parts.extend([
            "",
            "=== EXAMPLE ENVIRONMENTS FOR INSPIRATION ===",
            example_envs_ascii,
        ])

    prompt_parts.extend([
        "",
        "=== CONSTRAINTS ===",
        f"- Grid size: {config.min_grid_size}x{config.min_grid_size} to {config.max_grid_size}x{config.max_grid_size}",
        f"- Maximum entities: {config.max_entities}",
        "- The environment MUST remain solvable",
        "- Create a NEW name (different from parent)",
        "- Update the description to reflect changes",
    ])

    # Force egocentric for large mutations
    new_size_estimate = max(parent_width, parent_height)
    if mutation_type in ("increase_size", "scale_up"):
        new_size_estimate = min(new_size_estimate + 5, config.max_grid_size)
    if new_size_estimate > 15 or is_large:
        prompt_parts.extend([
            "",
            "IMPORTANT: Since this grid is/will be larger than 15x15, set:",
            '  "observation_type": "egocentric"',
            '  "egocentric_radius": 3',
        ])

    prompt_parts.extend([
        "",
        "=== VERIFICATION ===",
        "Before outputting, verify: can the agent reach the goal? Are all positions in bounds?",
        "",
        "=== YOUR TASK ===",
        "Output the MODIFIED environment specification as JSON.",
        "Output ONLY the JSON object, nothing else.",
    ])

    return "\n".join(prompt_parts)


# ---------------------------------------------------------------------------
# Repair prompt (mostly unchanged, added verification)
# ---------------------------------------------------------------------------

def build_repair_prompt(
    spec: dict | str,
    errors: list[str],
    validation_step: str,
) -> str:
    """Build a prompt to repair a failing spec.

    Args:
        spec: The failing spec (dict or JSON string).
        errors: List of error messages.
        validation_step: Which validation step failed (static/smoke/perf).

    Returns:
        The formatted prompt string.
    """
    import json

    schema_desc = get_schema_description()

    if isinstance(spec, str):
        spec_str = spec
    else:
        spec_str = json.dumps(spec, indent=2)

    prompt_parts = [
        "The following environment specification failed validation. Fix it.",
        "",
        "=== SCHEMA ===",
        schema_desc,
        "",
        "=== FAILING SPECIFICATION ===",
        spec_str,
        "",
        "=== VALIDATION STEP THAT FAILED ===",
        validation_step,
        "",
        "=== ERRORS ===",
    ]

    for error in errors:
        prompt_parts.append(f"- {error}")

    prompt_parts.extend([
        "",
        "=== REPAIR INSTRUCTIONS ===",
        "1. Analyze each error carefully — understand WHY it failed",
        "2. Fix ALL issues in the specification",
        "3. Ensure positions are within bounds (0 <= x < width, 0 <= y < height)",
        "4. Ensure at least one goal exists",
        "5. Ensure agent start is not on a wall",
        "6. Ensure every door has a matching key of the same color",
        "7. Trace a path from agent to goal — make sure it is not blocked by walls/doors without keys",
        "8. Keep all other valid aspects of the original design",
        "9. If the grid is larger than 15x15, set observation_type to 'egocentric' with egocentric_radius 3",
        "",
        "=== YOUR TASK ===",
        "Output the CORRECTED specification as JSON.",
        "Output ONLY the JSON object, nothing else.",
    ])

    return "\n".join(prompt_parts)


# ---------------------------------------------------------------------------
# Critic prompt (unchanged)
# ---------------------------------------------------------------------------

def build_critic_prompt(spec: dict) -> str:
    """Build a prompt for the critic to evaluate a spec."""
    import json

    prompt_parts = [
        "Evaluate the following gridworld environment specification.",
        "",
        "=== SPECIFICATION ===",
        json.dumps(spec, indent=2),
        "",
        "=== EVALUATION CRITERIA ===",
        "Rate each criterion from 1-5:",
        "1. Solvability: Can the agent reach the goal? (1=impossible, 5=definitely solvable)",
        "2. Difficulty: How hard is it? (1=trivial, 3=medium, 5=very hard)",
        "3. Novelty: How unique/interesting is the design? (1=basic, 5=very creative)",
        "4. Validity: Does the spec follow all rules? (1=many issues, 5=perfect)",
        "",
        "=== OUTPUT FORMAT ===",
        "Output a JSON object with these fields:",
        "{",
        '  "solvability": <1-5>,',
        '  "difficulty": <1-5>,',
        '  "novelty": <1-5>,',
        '  "validity": <1-5>,',
        '  "predicted_success_rate": <0.0-1.0>,',
        '  "issues": ["list", "of", "potential", "issues"],',
        '  "summary": "brief evaluation summary"',
        "}",
        "",
        "Output ONLY the JSON object, nothing else.",
    ]

    return "\n".join(prompt_parts)


# ---------------------------------------------------------------------------
# Difficulty bands (updated for larger grids)
# ---------------------------------------------------------------------------

DIFFICULTY_BANDS = {
    "easy": (0.7, 1.0),        # 70-100% success rate
    "medium": (0.4, 0.7),      # 40-70% success rate
    "hard": (0.15, 0.4),       # 15-40% success rate
    "very_hard": (0.0, 0.15),  # 0-15% success rate
}


def select_mutation_type(parent_success_rate: float | None) -> str:
    """Select an appropriate mutation type based on parent performance."""
    if parent_success_rate is None:
        return random.choice(MUTATION_TYPES)

    if parent_success_rate > 0.85:
        # Too easy, make harder
        return random.choice([
            "add_walls", "add_hazard", "add_key_door",
            "add_moving_obstacle", "increase_difficulty", "scale_up",
        ])
    elif parent_success_rate < 0.15:
        # Too hard, make easier
        return random.choice(["decrease_difficulty"])
    elif parent_success_rate < 0.4:
        # Hard-ish, either ease up or explore
        return random.choice([
            "decrease_difficulty", "change_archetype",
            "add_second_goal", "partial_observability",
        ])
    else:
        # In good range, explore all mutations
        return random.choice(MUTATION_TYPES)


def select_target_difficulty(recent_difficulties: list[float] | None = None) -> str:
    """Select a target difficulty to aim for.

    Args:
        recent_difficulties: Recent success rates to balance against.

    Returns:
        A difficulty band string.
    """
    if not recent_difficulties:
        return "medium"

    avg = sum(recent_difficulties) / len(recent_difficulties)

    # Balance: if recent environments are too easy, target harder
    if avg > 0.7:
        return random.choice(["medium", "hard", "very_hard"])
    elif avg > 0.5:
        return random.choice(["medium", "hard"])
    elif avg < 0.2:
        return random.choice(["easy", "medium"])
    elif avg < 0.35:
        return random.choice(["easy", "medium", "medium"])
    else:
        return "medium"
