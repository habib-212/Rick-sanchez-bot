"""Download and preprocess the Rick and Morty dialogue dataset for DialoGPT fine-tuning."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

DEFAULT_DATASET = "Prarabdha/Rick_and_Morty_Transcript"
FALLBACK_DATASET = "ysharma/rickandmorty"
RICK_NAMES = {"rick", "rick sanchez"}


def clean_line(text: str) -> str:
    """Normalize whitespace and stray wiki colons in a dialogue line."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"^\s*:\s*", "", text)
    text = re.sub(r"\s+:\s+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names across supported Rick and Morty transcript datasets."""
    col_map: dict[str, str] = {}
    lower_cols = {c.lower().strip(): c for c in df.columns}

    for candidate in ("speaker", "name", "character"):
        if candidate in lower_cols:
            col_map[lower_cols[candidate]] = "speaker"
            break

    for candidate in ("dialogue", "dialouge", "line", "text"):
        if candidate in lower_cols:
            col_map[lower_cols[candidate]] = "dialogue"
            break

    for candidate in ("episode no", "episode no.", "episode", "episode_no"):
        if candidate in lower_cols:
            col_map[lower_cols[candidate]] = "episode"
            break

    for candidate in ("season no.", "season no", "season", "season_no"):
        if candidate in lower_cols:
            col_map[lower_cols[candidate]] = "season"
            break

    df = df.rename(columns=col_map)
    if "speaker" not in df.columns or "dialogue" not in df.columns:
        raise ValueError(f"Expected speaker and dialogue columns, got: {list(df.columns)}")

    if "season" not in df.columns:
        df["season"] = 1
    if "episode" not in df.columns:
        df["episode"] = 1

    return df[["season", "episode", "speaker", "dialogue"]].copy()


def load_transcript_dataframe(dataset_name: str) -> pd.DataFrame:
    """Load the transcript dataset from Hugging Face Hub with a fallback."""
    try:
        ds = load_dataset(dataset_name, split="train")
        print(f"Loaded dataset: {dataset_name} ({len(ds)} rows)")
    except Exception as exc:
        if dataset_name == FALLBACK_DATASET:
            raise
        print(f"Failed to load {dataset_name} ({exc}); falling back to {FALLBACK_DATASET}")
        ds = load_dataset(FALLBACK_DATASET, split="train")
        print(f"Loaded fallback dataset: {FALLBACK_DATASET} ({len(ds)} rows)")

    df = ds.to_pandas()
    return normalize_columns(df)


def build_conversations(df: pd.DataFrame, context_window: int = 7) -> list[dict]:
    """Build (context_turns, rick_response) pairs within each episode."""
    df["speaker"] = df["speaker"].fillna("").map(lambda x: str(x).strip())
    df["dialogue"] = df["dialogue"].map(clean_line)
    df = df[(df["speaker"].str.len() > 0) & (df["dialogue"].str.len() > 0)].reset_index(drop=True)

    # Merge consecutive lines spoken by the same speaker in the same episode
    merged_rows: list[dict] = []
    for row in df.itertuples(index=False):
        if (
            merged_rows
            and merged_rows[-1]["season"] == row.season
            and merged_rows[-1]["episode"] == row.episode
            and merged_rows[-1]["speaker"].lower() == row.speaker.lower()
        ):
            merged_rows[-1]["dialogue"] = f"{merged_rows[-1]['dialogue']} {row.dialogue}"
        else:
            merged_rows.append(
                {
                    "season": row.season,
                    "episode": row.episode,
                    "speaker": row.speaker,
                    "dialogue": row.dialogue,
                }
            )

    merged_df = pd.DataFrame(merged_rows)
    examples: list[dict] = []

    for (_, _), ep_df in merged_df.groupby(["season", "episode"], sort=False):
        turns = ep_df[["speaker", "dialogue"]].to_dict("records")
        for idx, turn in enumerate(turns):
            if turn["speaker"].lower() in RICK_NAMES and idx > 0:
                start = max(0, idx - context_window)
                context = [turns[j]["dialogue"] for j in range(start, idx)]
                examples.append(
                    {
                        "context": context,
                        "response": turn["dialogue"],
                        "prev_speaker": turns[idx - 1]["speaker"],
                    }
                )

    return examples


def write_jsonl(records: list[dict], path: Path) -> None:
    """Write records to a JSONL file."""
    with path.open("w", encoding="utf-8") as f:
        for item in records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Rick & Morty dialogue data for DialoGPT.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Hugging Face dataset name.")
    parser.add_argument("--output-dir", default="data", help="Directory to write processed datasets.")
    parser.add_argument("--context-window", type=int, default=7, help="Number of prior turns to keep.")
    parser.add_argument("--val-size", type=float, default=0.1, help="Validation split fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_transcript_dataframe(args.dataset)
    examples = build_conversations(df, context_window=args.context_window)
    if not examples:
        raise RuntimeError("No Rick dialogue pairs were extracted from the dataset.")

    train_data, val_data = train_test_split(
        examples, test_size=args.val_size, random_state=args.seed, shuffle=True
    )

    write_jsonl(train_data, out_dir / "train.jsonl")
    write_jsonl(val_data, out_dir / "val.jsonl")

    csv_rows = [
        {
            "response": item["response"],
            "prev_speaker": item["prev_speaker"],
            "context": " | ".join(item["context"]),
        }
        for item in examples
    ]
    pd.DataFrame(csv_rows).to_csv(out_dir / "rick_dialogue_pairs.csv", index=False, encoding="utf-8")

    print(f"Total Rick dialogue examples: {len(examples)}")
    print(f"Train examples: {len(train_data)} -> {out_dir / 'train.jsonl'}")
    print(f"Val examples:   {len(val_data)} -> {out_dir / 'val.jsonl'}")
    print(f"CSV preview:    {out_dir / 'rick_dialogue_pairs.csv'}")


if __name__ == "__main__":
    main()
