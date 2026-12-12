# Local Reasoning Agent

LLM Agents — Assignment 1

## Requirements

- Windows 11 (or another OS supported by Ollama)
- Python 3.10 or later
- Ollama
- Model: `qwen3.8:27b`

No additional Python packages are required.

## Setup

Install Ollama, then download the required model:

```powershell
ollama pull qwen3.8:27b
ollama list
```

## Run

Open PowerShell in this project folder and run:

```powershell
python main.py --input input.json --output output.json
```

The program also accepts a JSON array containing multiple problems. Each problem must contain `id` and `problem` fields. The output contains the corresponding `id` and `answer` fields.

## Agent design

The agent uses a program-based solving step and an independent language-model solving step. It compares their results and invokes a verifier when they disagree or when the computed result is not unique. The final answer is formatted according to the requested answer format.

All model requests are sent to the local Ollama service. The default model is `qwen3.8:27b`.

## Optional settings

```powershell
python main.py --input input.json --output output.json --time-budget 300 --max-calls 4 --code-timeout 8
```

Available options include `--model`, `--host`, `--time-budget`, `--max-calls`, `--code-timeout`, `--request-timeout`, and `--num-ctx`.

## Tests

Run the automated tests with:

```powershell
python -m unittest discover -s tests -v
```
