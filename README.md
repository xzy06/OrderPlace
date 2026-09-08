# OrderPlace

**Discover macro placement ordering strategies with large language models and evolutionary search.**

[Paper: arXiv:2606.08904](https://arxiv.org/abs/2606.08904) · [Dataset setup](docs/DATASETS.md) · [Experiments](docs/EXPERIMENTS.md) · [Strategy API](docs/STRATEGIES.md) · [中文说明](README.zh-CN.md)

Macro placement order affects the quality of the resulting layout. OrderPlace searches for executable ordering strategies with an LLM, evaluates candidates through a lightweight greedy placement proxy, and refines placements using selected strategies. Shared initial guiding positions make candidate comparisons use the same placement probes.

```mermaid
flowchart LR
    A[Seed strategies] --> B[Shared greedy probes]
    B --> C[Top-K strategies and feedback]
    C --> D[LLM-generated strategy code]
    D --> B
    C --> E[EA guiding-position refinement]
    E --> F[Placement and HPWL]
```

## Installation

Use Python 3.10 or newer. Linux is the primary runtime for the multiprocessing experiment scripts. No GPU is required for the local placement evaluator; LLM inference is provided by the selected service.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For OpenAI, Anthropic, ChatAnywhere or Ollama connections:

```bash
python -m pip install -r requirements-llm.txt
```

The repository uses directly executable Python scripts. Run the commands below from the repository root; no package installation or parent research workspace is required.

## Try the offline example

```bash
python scripts/smoke_test.py
```

This temporary-directory test loads the bundled **synthetic four-macro fixture**, evaluates the built-in strategies, generates and evaluates one mock strategy, saves a population, and replays that strategy through a short EA run. It does not contact an LLM provider or download benchmark data. The fixture uses the `adaptec1` configuration key for compatibility and is **not the Adaptec1 benchmark**. Its output is only an installation check, not a research result.

To inspect the available strategies:

```bash
python EA_unified.py --list_generators
```

## Prepare benchmark data

Obtain the benchmark files separately and follow [docs/DATASETS.md](docs/DATASETS.md). For the standard Bookshelf loader:

```text
data/
└── adaptec1/
    ├── adaptec1_512.nodes
    ├── adaptec1.nets
    └── adaptec1.pl
```

```bash
export ORDERPLACE_DATA_ROOT=/path/to/your/benchmarks
python scripts/check_environment.py --dataset adaptec1
```

`--data_root` overrides the environment setting. `--cache_dir` / `ORDERPLACE_CACHE_DIR` controls the shared-layout cache; the default is `.cache/orderplace` beside the scripts. Grid configurations and the original dataset-specific numerical processing are retained in `common.py` and `place_db.py`.

BigBlue2/BigBlue4 use an external EAPlace loader and macro-selection files. Ariane uses external protobuf helpers. These optional integrations are described in the dataset guide and are not bundled.

## Discover strategies

Set the credential for the provider you intend to use. `MODEL_NAME` below must be a model supported by your provider/account.

```bash
export OPENAI_API_KEY='YOUR_API_KEY'
python run_evolution.py \
  --provider openai --model MODEL_NAME \
  --dataset adaptec1 --base_seed 42 \
  --n_samples 30 --n_workers 8 \
  --n_generations 3 --n_new_per_gen 4 --top_k_evolve 3 \
  --skip_ea \
  --save_dir outputs/search --stats_dir outputs/stats
```

The command evaluates ordering strategies and saves their code and scores. Remove `--skip_ea` and set `--top_k_ea 4 --ea_init_round 100 --ea_stop_round 3000` to invoke the original integrated EA stage. To keep all replay artifacts under one explicitly selected directory, use the separate replay command below.

Supported provider values are `openai`, `anthropic`, `chatanywhere`, `ollama`, and `mock`. Always pass `--provider mock` for offline generation; `--demo` by itself only changes the experiment budget. Mock outputs are predefined examples rather than discoveries.

Generated strategies are Python code executed by the evaluator. Run only code and saved populations you trust, in a dedicated experiment environment.

## Evaluate and replay strategies

```bash
# Probe selected built-in strategies using shared guiding positions.
python evaluate_unified.py --dataset adaptec1 \
  --generators area_desc degree_desc field_potential \
  --n_samples 30 --n_workers 8 --base_seed 42

# List strategies saved during the search.
python run_strategy_from_population.py --dataset adaptec1 \
  --search_dir outputs/search --list

# Replace STRATEGY_NAME with a name from that list.
python run_strategy_from_population.py --dataset adaptec1 \
  --search_dir outputs/search --strategy STRATEGY_NAME \
  --seeds 42,2026,2027 --parallel --n_parallel 3 \
  --init_round 100 --stop_round 3000 --save_dir outputs/replay
```

See [the experiment guide](docs/EXPERIMENTS.md) for provider configuration, ablation, continuation, output formats and recording the environment.

## Method and code map

A static strategy returns a complete order with `generate_order(ctx)`. A dynamic strategy selects the next macro with `select_next(ctx)`, optionally using `compute_priority(node_id, ctx)`. The context exposes macro attributes, connectivity and the current placement state.

The search uses the minimum probe HPWL among strategies with a valid-sample ratio of at least 0.5. Mean HPWL, standard deviation, evaluation time and LLM usage are also recorded. EA refinement exchanges guiding positions and accepts improving decoded placements.

| File | Responsibility |
| --- | --- |
| `run_evolution.py` | Main search CLI |
| `evolutionary_search.py` | Population archive, feedback prompts and search loop |
| `order_generator.py` | Strategy API, nine registered seed strategies, code loading |
| `evaluate_unified.py` | Shared guiding positions and parallel probe evaluation |
| `greedy_placer_unified.py` | Greedy placement used by EA |
| `EA_unified.py` | Guiding-position refinement |
| `llm_adapters.py` | Provider interfaces and offline adapter |
| `run_strategy_from_population.py` | Replay strategies across seeds |
| `place_db.py`, `common.py`, `paths.py` | Dataset loading, grids and resource paths |
| `visualize_evolution.py` | Plot saved population statistics |
| `llm_search.py` | Earlier priority-function search interface |

## Citation

**Order Matters: Unveiling the Hidden Impact of Macro Placement Sequences via Proxy-Guided LLM Evolution**  
Shibing Mo, Jing Liu, Jianchu Xu, and Ruilin Wu. arXiv:2606.08904, 2026.

```bibtex
@misc{mo2026ordermatters,
  title = {Order Matters: Unveiling the Hidden Impact of Macro Placement Sequences via Proxy-Guided LLM Evolution},
  author = {Shibing Mo and Jing Liu and Jianchu Xu and Ruilin Wu},
  year = {2026},
  eprint = {2606.08904},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2606.08904}
}
```

The machine-readable [CITATION.cff](CITATION.cff) enables GitHub's “Cite this repository” feature and points to the paper as the preferred citation.

## License and acknowledgments

This distribution retains the upstream WireMask-BBO [MIT license](LICENSE), including its copyright notice. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and external integrations. Benchmark datasets and external toolkits are obtained separately under their respective terms.

This public-source distribution includes the implementation, documentation and synthetic example. Historical experiment outputs, benchmark files, credentials and layout caches are not included. See [docs/RELEASE_NOTES.md](docs/RELEASE_NOTES.md) for the scope of the packaging changes.
