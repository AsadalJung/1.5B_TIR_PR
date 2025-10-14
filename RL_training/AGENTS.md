* 답변은 항상 한국어로
# Repository Guidelines

## Project Structure & Module Organization
This RL training stack extends the VERL framework inside `verl/`, where `trainer/` hosts PPO entry points, `workers/` contains the vLLM rollout worker with retrieval hooks, and `utils/` gathers shared helpers. Operational scripts live in `scripts/`, including GRPO launchers, response generation, and evaluation. Dataset parquet files sit under `data/processed/`, while training artefacts accumulate in `checkpoints*/` and `outputs/`. Update `verl/workers/rollout/vllm_rollout/vllm_rollout_coa.py` when pointing the search worker at a new FlashRAG endpoint.

## Build, Test, and Development Commands
Create a fresh environment and install dependencies with `pip install -r requirements.txt`. Kick off simulated training via `bash scripts/run_grpo_sequence_parallel_stage1.sh`; override Hydra options inline (for example `... trainer.total_training_steps=50`). For real-environment rollouts, edit the `BASE_URL` override then run `bash scripts/run_grpo_sequence_parallel_stage2.sh`. Convert distributed checkpoints to Hugging Face format with `python scripts/model_merger.py --local_dir <checkpoint_dir> [--hf_upload_path <repo>]`. Produce answers using `bash scripts/generate_response.sh` and score them with `python scripts/eval_response.py --pred <pred.csv> --gold data/processed/hotpot_qa/dev_60.parquet`.

## Coding Style & Naming Conventions
Python files follow 4-space indentation, type hints for new surfaces, and descriptive snake_case identifiers. Keep Hydra override flags in kebab-free, dot-delimited form to match existing launch scripts. Treat configuration constants (such as WANDB keys or search endpoints) as uppercase module-level variables and document any required environment variables in the relevant script header.

## Testing Guidelines
There is no standalone unit-test harness; instead, validate changes by running a short GRPO slice (e.g., `trainer.total_training_steps=5`) and confirming checkpoints land under `checkpoints_dir/`. Always run `python scripts/eval_response.py` against a held-out sample before publishing. When modifying retrieval behaviour, craft a minimal prompt batch and inspect the logged search results to ensure the mask and scoring logic still align with expectations.

## Commit & Pull Request Guidelines
Recent history uses short, imperative commit subjects (for example, "Update README.md"). Match that style, scope one logical change per commit, and reference issues inline when available. Pull requests should summarise motivation, list Hydra overrides or scripts touched, attach evaluation metrics or tables from `eval_result/`, and note whether external services (WANDB, FlashRAG) require reconfiguration.

## Security & Configuration Tips
Never commit live `WANDB_API_KEY` values or external URLs. Prefer exporting secrets locally before invoking launch scripts. When sharing configs, redact customer endpoints and confirm that `BASE_URL` defaults point at non-sensitive hosts. Rotate any temporary access tokens after running remote rollouts.
* 답변은 항상 한국어로
