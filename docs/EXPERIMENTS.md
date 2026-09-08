# Running experiments

All commands are run from the repository root after completing dataset setup. Use separate output directories for different datasets, seeds and ablation settings.

## Providers

| Provider | Credential | Model selection |
| --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | Pass `--model` explicitly |
| `anthropic` | `ANTHROPIC_API_KEY` | Pass `--model` explicitly |
| `chatanywhere` | `ChatAnywhere_API_KEY` | Pass a model supported by the service |
| `ollama` | None | Pull a local model and pass its name; server at localhost:11434 |
| `mock` | None | Predefined strategies; for integration checks only |

Use `requirements-llm.txt` for service clients. `.env.example` is an optional shell template; the Python scripts do not automatically load `.env`. Do not commit credentials.

The research CLI retains its original defaults: ChatAnywhere and its configured model. Specify both provider and model in recorded experiments. `--demo` reduces budgets but does not select a mock provider.

## Search only

```bash
python run_evolution.py --provider openai --model MODEL_NAME \
  --dataset adaptec1 --base_seed 42 --n_workers 8 --n_samples 30 \
  --n_generations 3 --n_new_per_gen 4 --top_k_evolve 3 --skip_ea \
  --save_dir outputs/adaptec1/seed42/search \
  --stats_dir outputs/adaptec1/seed42/stats
```

The proxy fitness uses the minimum HPWL across valid probes with a valid-ratio threshold of 0.5. Default CLI budgets are 30 probes, 3 generations, 4 proposals per generation, Top-3 prompt feedback, and Top-4 final EA candidates.

## No-history ablation

Add `--ablation_no_history` and use a distinct save/stats directory. Keep the dataset, probe count, generation budget, provider, model and seeds comparable.

## Continue from a saved population

```bash
python run_evolution.py --provider openai --model MODEL_NAME \
  --dataset adaptec1 --base_seed 42 --n_samples 30 \
  --continue_from outputs/adaptec1/seed42/search/population_adaptec1_seed42.json \
  --n_generations 2 --skip_ea \
  --save_dir outputs/adaptec1/seed42/continued \
  --stats_dir outputs/adaptec1/seed42/continued_stats
```

Explicitly match the original dataset, base seed, probe count and cache. The specified generation count is the number of additional rounds. The population is reloaded; usage/statistics describe the resumed session, so retain both sessions' records.

## Refine or replay selected strategies

```bash
python run_strategy_from_population.py --dataset adaptec1 \
  --search_dir outputs/adaptec1/seed42/search --list

python run_strategy_from_population.py --dataset adaptec1 \
  --search_dir outputs/adaptec1/seed42/search --strategy STRATEGY_NAME \
  --seeds 42,2026,2027 --parallel --n_parallel 3 \
  --init_round 100 --stop_round 3000 --save_dir outputs/adaptec1/replay
```

Always specify `--stop_round` when replaying. The separate replay script retains the original default, which may exceed the intended experiment budget. To run a built-in strategy directly:

```bash
python EA_unified.py --dataset adaptec1 --seed 42 \
  --order_generator field_potential --init_round 100 --stop_round 3000 \
  --save_dir outputs/adaptec1/builtin
```

## Outputs

| Output | Contents |
| --- | --- |
| `SAVE_DIR/population_DATASET_seedSEED.json` | Strategy source, generation tags and evaluation metrics |
| `STATS_DIR/experiment_stats_DATASET_seedSEED.json` | LLM usage, evaluation logs and generation summaries |
| `EA_SAVE_DIR/curve/*.csv` | Evaluation values and timestamps during refinement |
| `EA_SAVE_DIR/placement/*.csv` | Appended placement snapshots; each begins with a timestamp |
| `.cache/orderplace/*.pkl` | Shared guiding positions |

When running integrated final EA from `run_evolution.py`, built-in results use `SAVE_DIR/ea_results`, while custom-strategy results retain the original `result/EA_custom` location. The separate replay command consistently uses its explicit `--save_dir`. `final_results_DATASET.json` is produced by the integrated stage; inspect the actual custom output directory for custom layouts.

Population/statistics JSON follows the original Python serializer and can contain `Infinity` for failed evaluations. Python's `json` loader accepts this; strict JSON consumers may need to normalize non-finite values.

To plot saved population statistics:

```bash
python visualize_evolution.py 'outputs/adaptec1/seed42/search/population_*.json' \
  -o outputs/adaptec1/population.png
```

This utility plots per-generation population statistics. Its default selection is based on mean probe HPWL; distinguish it from the search's minimum-HPWL fitness and cumulative-best history when reporting figures.

## Record the environment

Save the exact command, source revision, provider/model, seeds, dataset preprocessing, grid configuration, cache selection and installed versions alongside each run:

```bash
python -m pip freeze > outputs/environment.txt
```

This public distribution contains no benchmark performance claims or bundled historical results. The offline test verifies execution paths only. Linux/Python 3.12 was used for local packaging validation; CI additionally declares Python 3.10 and 3.12 jobs.
