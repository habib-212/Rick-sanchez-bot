[README.md](https://github.com/user-attachments/files/35973990/README.md)
# Rick Sanchez Bot (DialoGPT + Hugging Face Transformers)

An AI-powered Rick Sanchez chatbot built by fine-tuning **Microsoft DialoGPT** (`microsoft/DialoGPT-small`) on *Rick and Morty* episode transcripts using Hugging Face `transformers`, PyTorch, and Gradio.

## Project Structure

- [prepare_data.py](prepare_data.py) — Downloads the *Rick and Morty* transcript dataset, merges consecutive speaker turns per episode, builds multi-turn context/response pairs for Rick, and writes `data/train.jsonl`, `data/val.jsonl`, and `data/rick_dialogue_pairs.csv`.
- [train.py](train.py) — Fine-tunes `microsoft/DialoGPT-small` with context-masked causal language modeling loss (loss computed only on Rick's response tokens) and saves the best checkpoint to `models/rick-dialogpt`.
- [app.py](app.py) — Launches a real-time Gradio chat interface for multi-turn conversations with adjustable decoding controls.
- [requirements.txt](requirements.txt) — Python dependencies.

## Quickstart

```powershell
# 1. Prepare dataset
.venv\Scripts\python.exe prepare_data.py

# 2. Fine-tune DialoGPT
.venv\Scripts\python.exe train.py --epochs 4

# 3. Launch Gradio chatbot
.venv\Scripts\python.exe app.py
```
