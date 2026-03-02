"""Bug prediction pipeline.

This script:
1. Mines a Git repository with PyDriller.
2. Extracts per-file metrics (LOC, churn, commits, authors).
3. Builds a CSV dataset.
4. Trains a Logistic Regression model.
5. Saves the trained model bundle.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Set

import joblib
import pandas as pd
from pydriller import Repository
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BUG_KEYWORDS = (
    "bug",
    "fix",
    "defect",
    "issue",
    "error",
    "patch",
)


@dataclass
class FileStats:
    """Stores all aggregated metrics for a single file."""

    loc: int = 0
    churn: int = 0
    commit_count: int = 0
    commit_hashes: Set[str] = field(default_factory=set)
    authors: Set[str] = field(default_factory=set)
    bug_fix_touches: int = 0


def is_bug_fix_commit(message: str | None) -> bool:
    """Return True if a commit message looks like a bug-fix commit."""
    msg = (message or "").lower()
    return any(keyword in msg for keyword in BUG_KEYWORDS)


def mine_repository(repo_path: str) -> pd.DataFrame:
    """Walk through commits and aggregate metrics per file."""
    per_file: Dict[str, FileStats] = defaultdict(FileStats)

    for commit in Repository(repo_path, only_no_merge=True).traverse_commits():
        author_name = commit.author.name if commit.author else "unknown"
        bug_fix_commit = is_bug_fix_commit(commit.msg)

        for modified_file in commit.modified_files:
            file_path = modified_file.new_path or modified_file.old_path
            if not file_path:
                continue

            stats = per_file[file_path]

            # 1) LOC (we store the latest observed nloc for the file)
            stats.loc = int(modified_file.nloc or stats.loc or 0)

            # 2) Churn = lines added + lines deleted, accumulated over history
            lines_added = int(modified_file.added_lines or 0)
            lines_deleted = int(modified_file.deleted_lines or 0)
            stats.churn += lines_added + lines_deleted

            # 3) Number of commits affecting the file
            if commit.hash not in stats.commit_hashes:
                stats.commit_hashes.add(commit.hash)
                stats.commit_count += 1

            # 4) Number of distinct authors touching the file
            stats.authors.add(author_name)

            # Label helper: number of times file appears in a bug-fix commit
            if bug_fix_commit:
                stats.bug_fix_touches += 1

    rows = []
    for path, stats in per_file.items():
        rows.append(
            {
                "file_path": path,
                "loc": stats.loc,
                "churn": stats.churn,
                "commit_count": stats.commit_count,
                "author_count": len(stats.authors),
                "bug_fix_touches": stats.bug_fix_touches,
                # Binary target: touched by >=1 bug-fix commit
                "bug_prone": int(stats.bug_fix_touches > 0),
            }
        )

    dataset = pd.DataFrame(rows).sort_values("file_path").reset_index(drop=True)
    return dataset


def train_model(dataset: pd.DataFrame):
    """Train Logistic Regression model from mined file metrics."""
    features = ["loc", "churn", "commit_count", "author_count"]
    X = dataset[features]
    y = dataset["bug_prone"]

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    # If we have at least 2 classes, use a holdout split; otherwise train directly.
    if y.nunique() > 1 and len(dataset) >= 10:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)
        print(f"Validation accuracy: {accuracy:.3f}")
    else:
        model.fit(X, y)
        print(
            "Dataset has a single class or too few rows for holdout split; "
            "trained on full dataset."
        )

    return model, features


def run_pipeline(repo_path: str, csv_output: Path, model_output: Path) -> None:
    """Execute full mining + training pipeline."""
    print(f"Mining repository: {repo_path}")
    dataset = mine_repository(repo_path)

    if dataset.empty:
        raise RuntimeError("No file history found in repository; dataset is empty.")

    csv_output.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(csv_output, index=False)
    print(f"Saved dataset to: {csv_output}")

    model, features = train_model(dataset)

    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": features,
        },
        model_output,
    )
    print(f"Saved model bundle to: {model_output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bug prediction mining + training pipeline")
    parser.add_argument("--repo", required=True, help="Path to local Git repository to mine")
    parser.add_argument(
        "--csv-output",
        default="artifacts/file_metrics.csv",
        help="Where to write the metrics dataset CSV",
    )
    parser.add_argument(
        "--model-output",
        default="artifacts/bug_model.joblib",
        help="Where to write the trained model",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(
        repo_path=args.repo,
        csv_output=Path(args.csv_output),
        model_output=Path(args.model_output),
    )


if __name__ == "__main__":
    main()
