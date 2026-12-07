"""Fine-tune Microsoft DialoGPT on the Rick and Morty dialogue dataset."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)


class RickDialogueDataset(Dataset):
    """Causal LM dataset with context masking so loss is computed only on Rick's response."""

    def __init__(
        self,
        jsonl_path: Path,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 256,
    ) -> None:
        self.samples: list[dict[str, list[int]]] = []
        eos_id = tokenizer.eos_token_id
        if eos_id is None:
            raise ValueError("Tokenizer must define an eos_token_id.")

        with jsonl_path.open("r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]

        for item in records:
            resp_ids = tokenizer.encode(item["response"], add_special_tokens=False)
            max_resp_len = max_length - 16
            if len(resp_ids) > max_resp_len:
                resp_ids = resp_ids[:max_resp_len]
            resp_ids = resp_ids + [eos_id]

            budget = max_length - len(resp_ids)
            context_chunks: list[list[int]] = []
            used = 0

            # Keep the most recent context turns that fit within the token budget.
            for turn in reversed(item["context"]):
                turn_ids = tokenizer.encode(turn, add_special_tokens=False) + [eos_id]
                if used + len(turn_ids) <= budget:
                    context_chunks.append(turn_ids)
                    used += len(turn_ids)
                elif not context_chunks and budget > 1:
                    # Ensure at least the latest turn's tail is kept if a single turn exceeds budget.
                    kept = turn_ids[-(budget - 1) :]
                    if kept[-1] != eos_id:
                        kept.append(eos_id)
                    context_chunks.append(kept)
                    used += len(kept)
                    break
                else:
                    break

            context_ids = [tok for chunk in reversed(context_chunks) for tok in chunk]
            input_ids = context_ids + resp_ids
            attention_mask = [1] * len(input_ids)
            labels = ([-100] * len(context_ids)) + resp_ids

            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


@dataclass
class CausalDialogueCollator:
    """Pad variable-length dialogue sequences dynamically per batch."""

    pad_token_id: int

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DialoGPT on Rick Sanchez dialogue.")
    parser.add_argument("--model-name", default="microsoft/DialoGPT-small")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="models/rick-dialogpt")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 mixed precision.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.jsonl"
    val_path = data_dir / "val.jsonl"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("Missing train.jsonl or val.jsonl. Run prepare_data.py first.")

    use_cuda = torch.cuda.is_available()
    use_fp16 = bool(args.fp16 and use_cuda)
    device_label = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"Training {args.model_name} on {device_label} (fp16={use_fp16})")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=torch.float32)
    model.config.pad_token_id = tokenizer.pad_token_id

    train_dataset = RickDialogueDataset(train_path, tokenizer, max_length=args.max_length)
    val_dataset = RickDialogueDataset(val_path, tokenizer, max_length=args.max_length)
    print(f"Loaded {len(train_dataset)} train samples and {len(val_dataset)} val samples.")

    collator = CausalDialogueCollator(pad_token_id=tokenizer.pad_token_id)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=20,
        fp16=use_fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=25,
        report_to="none",
        seed=args.seed,
        dataloader_pin_memory=use_cuda,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
    )

    trainer.train()

    metrics = trainer.evaluate()
    eval_loss = metrics.get("eval_loss")
    if eval_loss is not None:
        ppl = math.exp(eval_loss) if eval_loss < 20 else float("inf")
        print(f"Final eval_loss={eval_loss:.4f}, perplexity={ppl:.2f}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"Saved fine-tuned model and tokenizer to {out_dir}")


if __name__ == "__main__":
    main()
