"""Real-time Gradio chatbot app for the fine-tuned Rick Sanchez DialoGPT model."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models" / "rick-dialogpt"


def extract_text(content: Any) -> str:
    """Extract plain text from Gradio message content (string or structured parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return " ".join(p for p in parts if p).strip()
    return str(content or "")


def history_to_turns(history: list[Any]) -> list[str]:
    """Convert Gradio chat history (tuple-based or message-dict-based) into flat turns."""
    turns: list[str] = []
    for entry in history:
        if isinstance(entry, dict):
            text = extract_text(entry.get("content", "")).strip()
            if text:
                turns.append(text)
        elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
            user_msg = extract_text(entry[0]).strip()
            bot_msg = extract_text(entry[1]).strip()
            if user_msg:
                turns.append(user_msg)
            if bot_msg:
                turns.append(bot_msg)
    return turns


class RickBot:
    """Wrapper around the fine-tuned DialoGPT model for multi-turn generation."""

    def __init__(self, model_dir: Path) -> None:
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Model directory not found: {model_dir}. Run train.py first."
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(str(model_dir))
        self.model.to(self.device)
        self.model.eval()
        self.max_context_tokens = 384

    def generate_reply(
        self,
        message: str,
        history: list[Any],
        temperature: float = 0.70,
        top_p: float = 0.90,
        top_k: int = 50,
        max_new_tokens: int = 70,
    ) -> str:
        """Generate a Rick-style response given the user message and chat history."""
        user_text = message.strip()
        if not user_text:
            return "Say something, Morty. I don't have all day."

        eos_id = self.tokenizer.eos_token_id
        all_turns = history_to_turns(history) + [user_text]

        # Pack the most recent turns within max_context_tokens.
        selected_chunks: list[list[int]] = []
        used = 0
        for turn in reversed(all_turns):
            ids = self.tokenizer.encode(turn, add_special_tokens=False) + [eos_id]
            if used + len(ids) <= self.max_context_tokens:
                selected_chunks.append(ids)
                used += len(ids)
            elif not selected_chunks:
                kept = ids[-(self.max_context_tokens - 1) :]
                if kept[-1] != eos_id:
                    kept.append(eos_id)
                selected_chunks.append(kept)
                break
            else:
                break

        prompt_ids = [tok for chunk in reversed(selected_chunks) for tok in chunk]
        input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_tensor)

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=input_tensor,
                attention_mask=attention_mask,
                max_new_tokens=int(max_new_tokens),
                do_sample=temperature > 0.0,
                temperature=max(float(temperature), 0.05),
                top_p=float(top_p),
                top_k=int(top_k),
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated = output_ids[0, input_tensor.shape[-1] :]
        reply = self.tokenizer.decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()
        reply = re.sub(r"\s+([,.!?])", r"\1", reply)
        return reply or "*burp* What?"


def build_demo(bot: RickBot) -> gr.ChatInterface:
    """Create the Gradio ChatInterface."""
    return gr.ChatInterface(
        fn=bot.generate_reply,
        title="Rick Sanchez Chatbot (DialoGPT)",
        description=(
            "Chat with a fine-tuned Microsoft DialoGPT model trained on Rick and Morty "
            "transcripts. Adjust decoding controls below to tune Rick's chaos."
        ),
        examples=[
            ["Hey Rick, what are we doing today?", 0.70, 0.90, 50, 70],
            ["Morty says we broke the portal gun again.", 0.70, 0.90, 50, 70],
            ["What is the meaning of life, Rick?", 0.75, 0.90, 50, 80],
            ["Should we tell Jerry about the Cronenbergs?", 0.70, 0.90, 50, 70],
        ],
        additional_inputs=[
            gr.Slider(0.1, 1.5, value=0.70, step=0.05, label="Temperature"),
            gr.Slider(0.1, 1.0, value=0.90, step=0.02, label="Top-p"),
            gr.Slider(10, 100, value=50, step=5, label="Top-k"),
            gr.Slider(20, 160, value=70, step=10, label="Max New Tokens"),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Rick Sanchez Gradio chatbot.")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Path to fine-tuned model.")
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind.")
    parser.add_argument("--port", type=int, default=7860, help="Port to serve Gradio on.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    args = parser.parse_args()

    bot = RickBot(Path(args.model_dir))
    demo = build_demo(bot)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
