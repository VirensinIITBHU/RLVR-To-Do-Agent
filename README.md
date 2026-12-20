# RLVR To Do Agent: Teaching a 1.5B Model to Use Tools with Verifiable Rewards

A small, end to end **Reinforcement Learning with Verifiable Rewards (RLVR)** pipeline. A Python state machine is the environment, a pure Python function is the reward, and a 1.5B model learns to plan structured tool calls through LoRA SFT and then GRPO.

There are no agent frameworks and no LLM judge. Every reward comes from checking the final state of the environment.

## Pipeline

1. **Deterministic environment** (`to_do_agent.py`). A `TodoList` state machine with two tools, `add` and `complete`. The verifier reads the final list state and returns a reward between 0.0 and 1.0.
2. **Teacher data with rejection sampling** (`batch_generator.py`). `openai/gpt-oss-120b` (via Groq) solves randomized tasks inside a reflection loop: when the verifier scores below 1.0, the current state and the penalty are fed back so the model can correct itself. Only runs that score a perfect 1.0 are kept, until 50 verified trajectories are written to `trajectories.jsonl`.
3. **SFT distillation** (`train_sft.py`). `Qwen/Qwen2.5-1.5B-Instruct` is fine tuned with LoRA (r = 16, alpha = 32) using TRL's `SFTTrainer`, mainly to learn the JSON tool call schema.
4. **GRPO** (`train_sota.py`). TRL's `GRPOTrainer` samples 4 plans per prompt over 1,000 randomized prompts and scores each with three rewards:
   * `format_reward`: the output parses into tool calls.
   * `validity_reward`: every call names a real tool with valid arguments.
   * `environment_reward`: the plan is replayed in a fresh environment, and full reward is given only when the right number of items exists and exactly the target item is complete.

   Prompts are randomized across 6 phrasings, 1 to 4 new items, and an optional pre existing list (so task IDs are offset), which stops the model from memorizing one pattern. A preflight check runs the reward function on a known completion before training starts.

## Files

| File | What it does |
| --- | --- |
| `to_do_agent.py` | Environment, tools, verifier and the reflection loop |
| `batch_generator.py` | Teacher rollouts with rejection sampling |
| `train_sft.py` | LoRA SFT on the verified trajectories |
| `train_grpo.py`, `train_sota.py` | GRPO training (the second is the final version with three rewards) |
| `eval_local.py` | Compares the base model and the SFT adapter on the same prompt |
| `eval_grpo.py` | Runs the GRPO adapter and prints its verifier score and final state |
| `app.py` | Gradio UI for the locally trained adapter (no API calls) |
| `app_groq.py` | Gradio UI backed by a hosted model through Groq |

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch transformers peft trl datasets accelerate gradio groq openai
```

```bash
export GROQ_API_KEY="your_api_key_here"   # only needed for teacher data or app_groq.py
python batch_generator.py                 # 1. collect verified trajectories
python train_sft.py                       # 2. LoRA SFT
python train_sota.py                      # 3. GRPO
python eval_local.py                      # base vs SFT, scored by the verifier
python eval_grpo.py                       # GRPO adapter, scored by the verifier
python app.py                             # UI at http://127.0.0.1:7860
```

## Evaluation

Every evaluation script replays the model's plan in a fresh `TodoList` and reports the verifier score (1.0 means the final state is exactly right), together with the final list state. Because the score comes from the environment and not from a judge model, results are reproducible and cheap to check.
