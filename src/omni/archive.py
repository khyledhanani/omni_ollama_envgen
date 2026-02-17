"""Archive storage for environments using SQLite.

Stores:
- Environment specs (JSON)
- Validation results
- Training metrics
- Parent-child relationships
- Novelty scores
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from omni.config import get_config


@dataclass
class EnvironmentRecord:
    """A record of an environment in the archive."""

    id: str
    name: str
    description: str
    spec_json: str
    spec_hash: str
    parent_id: str | None
    status: str  # pending, validated, trained, failed
    validation_passed: bool | None
    validation_issues: list[str] | None
    validation_stats: dict | None
    training_metrics: dict | None
    novelty_score: float | None
    difficulty_estimate: float | None
    created_at: datetime
    updated_at: datetime

    @property
    def spec(self) -> dict:
        """Get the spec as a dictionary."""
        return json.loads(self.spec_json)

    @property
    def success_rate(self) -> float | None:
        """Get the success rate from training metrics."""
        if self.training_metrics:
            return self.training_metrics.get("success_rate")
        return None

    @property
    def mean_reward(self) -> float | None:
        """Get the mean reward from training metrics."""
        if self.training_metrics:
            return self.training_metrics.get("mean_reward")
        return None


class Archive:
    """SQLite-based archive for environment storage."""

    def __init__(self, db_path: Path | str | None = None):
        """Initialize the archive.

        Args:
            db_path: Path to SQLite database file.
        """
        if db_path is None:
            db_path = get_config().archive_path

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Initialize the database schema."""
        conn = self._get_connection()
        try:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS environments (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT,
                    spec_json TEXT NOT NULL,
                    spec_hash TEXT NOT NULL UNIQUE,
                    parent_id TEXT,
                    status TEXT DEFAULT 'pending',
                    validation_passed INTEGER,
                    validation_issues TEXT,
                    validation_stats TEXT,
                    training_metrics TEXT,
                    novelty_score REAL,
                    difficulty_estimate REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (parent_id) REFERENCES environments(id)
                )
            """)

            # Index for efficient queries
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_status ON environments(status)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_novelty ON environments(novelty_score)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_difficulty ON environments(difficulty_estimate)
            """)

            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _hash_spec(spec: dict | str) -> str:
        """Generate a hash for a spec."""
        if isinstance(spec, dict):
            spec_str = json.dumps(spec, sort_keys=True)
        else:
            spec_str = spec
        return hashlib.sha256(spec_str.encode()).hexdigest()[:16]

    @staticmethod
    def _generate_id() -> str:
        """Generate a unique ID."""
        import uuid
        return str(uuid.uuid4())[:8]

    def add(
        self,
        spec: dict | str,
        parent_id: str | None = None,
        novelty_score: float | None = None,
    ) -> str:
        """Add a new environment to the archive.

        Args:
            spec: Environment spec (dict or JSON string).
            parent_id: Optional parent environment ID.
            novelty_score: Optional pre-computed novelty score.

        Returns:
            The ID of the new environment.

        Raises:
            ValueError: If the spec already exists (duplicate hash).
        """
        if isinstance(spec, str):
            spec_json = spec
            spec_dict = json.loads(spec)
        else:
            spec_dict = spec
            spec_json = json.dumps(spec)

        spec_hash = self._hash_spec(spec_dict)
        env_id = self._generate_id()

        conn = self._get_connection()
        try:
            conn.execute(
                """
                INSERT INTO environments
                (id, name, description, spec_json, spec_hash, parent_id, novelty_score)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    env_id,
                    spec_dict.get("name", "unnamed"),
                    spec_dict.get("description", ""),
                    spec_json,
                    spec_hash,
                    parent_id,
                    novelty_score,
                ),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            # Duplicate hash - spec already exists
            raise ValueError(f"Environment with hash {spec_hash} already exists")
        finally:
            conn.close()

        return env_id

    def exists(self, spec: dict | str) -> bool:
        """Check if a spec already exists in the archive.

        Args:
            spec: Environment spec to check.

        Returns:
            True if the spec exists.
        """
        spec_hash = self._hash_spec(spec)

        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT 1 FROM environments WHERE spec_hash = ?",
                (spec_hash,),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def get(self, env_id: str) -> EnvironmentRecord | None:
        """Get an environment by ID.

        Args:
            env_id: The environment ID.

        Returns:
            EnvironmentRecord or None if not found.
        """
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT * FROM environments WHERE id = ?",
                (env_id,),
            ).fetchone()

            if row is None:
                return None

            return self._row_to_record(row)
        finally:
            conn.close()

    def _row_to_record(self, row: sqlite3.Row) -> EnvironmentRecord:
        """Convert a database row to an EnvironmentRecord."""
        return EnvironmentRecord(
            id=row["id"],
            name=row["name"],
            description=row["description"],
            spec_json=row["spec_json"],
            spec_hash=row["spec_hash"],
            parent_id=row["parent_id"],
            status=row["status"],
            validation_passed=bool(row["validation_passed"]) if row["validation_passed"] is not None else None,
            validation_issues=json.loads(row["validation_issues"]) if row["validation_issues"] else None,
            validation_stats=json.loads(row["validation_stats"]) if row["validation_stats"] else None,
            training_metrics=json.loads(row["training_metrics"]) if row["training_metrics"] else None,
            novelty_score=row["novelty_score"],
            difficulty_estimate=row["difficulty_estimate"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def update_validation(
        self,
        env_id: str,
        passed: bool,
        issues: list[str] | None = None,
        stats: dict | None = None,
    ) -> None:
        """Update validation results for an environment.

        Args:
            env_id: The environment ID.
            passed: Whether validation passed.
            issues: List of validation issues.
            stats: Validation statistics.
        """
        status = "validated" if passed else "failed"

        conn = self._get_connection()
        try:
            conn.execute(
                """
                UPDATE environments SET
                    validation_passed = ?,
                    validation_issues = ?,
                    validation_stats = ?,
                    status = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (
                    int(passed),
                    json.dumps(issues) if issues else None,
                    json.dumps(stats) if stats else None,
                    status,
                    env_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def update_training(
        self,
        env_id: str,
        metrics: dict,
    ) -> None:
        """Update training metrics for an environment.

        Args:
            env_id: The environment ID.
            metrics: Training metrics dictionary.
        """
        # Extract difficulty estimate from success rate
        success_rate = metrics.get("success_rate", 0.5)
        difficulty = 1.0 - success_rate  # Higher difficulty = lower success rate

        conn = self._get_connection()
        try:
            conn.execute(
                """
                UPDATE environments SET
                    training_metrics = ?,
                    difficulty_estimate = ?,
                    status = 'trained',
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (
                    json.dumps(metrics),
                    difficulty,
                    env_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def update_novelty(self, env_id: str, novelty_score: float) -> None:
        """Update novelty score for an environment.

        Args:
            env_id: The environment ID.
            novelty_score: The novelty score (0-1).
        """
        conn = self._get_connection()
        try:
            conn.execute(
                """
                UPDATE environments SET
                    novelty_score = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (novelty_score, env_id),
            )
            conn.commit()
        finally:
            conn.close()

    def get_recent(self, limit: int = 10, status: str | None = None) -> list[EnvironmentRecord]:
        """Get recent environments.

        Args:
            limit: Maximum number to return.
            status: Filter by status.

        Returns:
            List of EnvironmentRecords.
        """
        conn = self._get_connection()
        try:
            if status:
                rows = conn.execute(
                    """
                    SELECT * FROM environments
                    WHERE status = ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM environments
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

            return [self._row_to_record(row) for row in rows]
        finally:
            conn.close()

    def get_trained(self, limit: int | None = None) -> list[EnvironmentRecord]:
        """Get all trained environments.

        Args:
            limit: Optional maximum number to return.

        Returns:
            List of trained EnvironmentRecords.
        """
        conn = self._get_connection()
        try:
            if limit:
                rows = conn.execute(
                    """
                    SELECT * FROM environments
                    WHERE status = 'trained'
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM environments
                    WHERE status = 'trained'
                    ORDER BY created_at DESC
                    """,
                ).fetchall()

            return [self._row_to_record(row) for row in rows]
        finally:
            conn.close()

    def get_by_difficulty(
        self,
        min_difficulty: float = 0.0,
        max_difficulty: float = 1.0,
        limit: int = 10,
    ) -> list[EnvironmentRecord]:
        """Get environments within a difficulty range.

        Args:
            min_difficulty: Minimum difficulty (0-1).
            max_difficulty: Maximum difficulty (0-1).
            limit: Maximum number to return.

        Returns:
            List of EnvironmentRecords.
        """
        conn = self._get_connection()
        try:
            rows = conn.execute(
                """
                SELECT * FROM environments
                WHERE status = 'trained'
                  AND difficulty_estimate >= ?
                  AND difficulty_estimate <= ?
                ORDER BY novelty_score DESC
                LIMIT ?
                """,
                (min_difficulty, max_difficulty, limit),
            ).fetchall()

            return [self._row_to_record(row) for row in rows]
        finally:
            conn.close()

    def get_candidates_for_mutation(self, limit: int = 5) -> list[EnvironmentRecord]:
        """Get good candidates for mutation.

        Prefers environments that are:
        - Successfully trained
        - Medium difficulty (20-80% success rate)
        - High novelty

        Args:
            limit: Maximum number to return.

        Returns:
            List of EnvironmentRecords.
        """
        conn = self._get_connection()
        try:
            rows = conn.execute(
                """
                SELECT * FROM environments
                WHERE status = 'trained'
                  AND difficulty_estimate >= 0.2
                  AND difficulty_estimate <= 0.8
                ORDER BY novelty_score DESC, RANDOM()
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

            return [self._row_to_record(row) for row in rows]
        finally:
            conn.close()

    def count(self, status: str | None = None) -> int:
        """Count environments in the archive.

        Args:
            status: Optional status filter.

        Returns:
            Count of environments.
        """
        conn = self._get_connection()
        try:
            if status:
                row = conn.execute(
                    "SELECT COUNT(*) as count FROM environments WHERE status = ?",
                    (status,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) as count FROM environments",
                ).fetchone()

            return row["count"]
        finally:
            conn.close()

    def get_all_specs(self) -> list[dict]:
        """Get all specs as dictionaries (for novelty computation).

        Returns:
            List of spec dictionaries.
        """
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT spec_json FROM environments",
            ).fetchall()

            return [json.loads(row["spec_json"]) for row in rows]
        finally:
            conn.close()

    def get_summary(self) -> dict:
        """Get a summary of the archive state.

        Returns:
            Dictionary with summary statistics.
        """
        conn = self._get_connection()
        try:
            total = conn.execute("SELECT COUNT(*) as c FROM environments").fetchone()["c"]
            trained = conn.execute(
                "SELECT COUNT(*) as c FROM environments WHERE status = 'trained'"
            ).fetchone()["c"]
            failed = conn.execute(
                "SELECT COUNT(*) as c FROM environments WHERE status = 'failed'"
            ).fetchone()["c"]

            avg_novelty = conn.execute(
                "SELECT AVG(novelty_score) as avg FROM environments WHERE novelty_score IS NOT NULL"
            ).fetchone()["avg"]
            avg_difficulty = conn.execute(
                "SELECT AVG(difficulty_estimate) as avg FROM environments WHERE difficulty_estimate IS NOT NULL"
            ).fetchone()["avg"]

            return {
                "total": total,
                "trained": trained,
                "failed": failed,
                "pending": total - trained - failed,
                "avg_novelty": avg_novelty,
                "avg_difficulty": avg_difficulty,
            }
        finally:
            conn.close()


# Global archive instance
_archive: Archive | None = None


def get_archive() -> Archive:
    """Get the global archive instance."""
    global _archive
    if _archive is None:
        _archive = Archive()
    return _archive


def set_archive(archive: Archive) -> None:
    """Set the global archive instance."""
    global _archive
    _archive = archive
