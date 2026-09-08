# Dataset setup

## Bookshelf benchmarks

Configure the benchmark root with `--data_root /path/to/benchmarks` or `ORDERPLACE_DATA_ROOT`. The default is the repository's `data/` directory. Workers inherit this configuration.

For Adaptec, BigBlue1/BigBlue3 and Superblue, the retained loader expects:

```text
BENCHMARK_ROOT/
└── DATASET/
    ├── DATASET_512.nodes
    ├── DATASET.nets
    └── DATASET.pl
```

The `_512.nodes` file represents the prepared macro selection used by the research setup. Do not simply rename a full `.nodes` file unless it contains the intended selection. The selected macros are entries marked `terminal`. Nets reference those node names and include pin offsets. Standard `.pl` coordinates supply the original locations used by the loader. The minimal files in `examples/toy_data/adaptec1/` illustrate the accepted syntax, not the real benchmark contents.

Grid settings live in `common.py`. This release preserves the supplied grid values and the Superblue processing in `place_db.py`. Use benchmark preprocessing consistent with the intended experiment setup. No automatic rescaling or new numerical configuration is introduced by the release packaging.

```bash
python scripts/check_environment.py --data_root /path/to/benchmarks --dataset superblue1
```

This checks dependencies and required paths without loading the full netlist or making API requests. To actually load the data and generate probes:

```bash
python evaluate_unified.py --data_root /path/to/benchmarks \
  --dataset superblue1 --generate_layouts --n_samples 30 --base_seed 42
```

## BigBlue2 and BigBlue4

These datasets retain the EAPlace integration. Supply an external checkout:

```bash
export ORDERPLACE_EAPLACE_ROOT=/path/to/EAPlace-master
python scripts/check_environment.py --dataset bigblue2
```

The checkout must provide:

```text
EAPlace-master/
├── placedb.py
└── node_list/
    ├── node_list_bigblue2_1024.pkl
    └── node_list_bigblue4_1024.pkl
```

Configure that checkout's **own** data loader to locate its Bookshelf files. OrderPlace's `--data_root` controls the local loader; it does not rewrite an external EAPlace installation or override its internal paths. Confirm the external loader can run `PlaceDB("bigblue2")` from its checkout before launching a search. The adapter reads its macro flags, pins and netlist.

## Ariane

The optional Ariane loader expects `BENCHMARK_ROOT/ariane/netlist.pb.txt`, the importable `ariane.read_info` helper, and `place_db_proto.py` in the benchmark root or Ariane directory. These external helpers and their protobuf dependencies are not bundled. The Bookshelf-only quickstart does not require them.

## Shared-layout caches

The default cache directory is `.cache/orderplace` beside the scripts. Override it with `--cache_dir` or `ORDERPLACE_CACHE_DIR`. Files are named:

```text
initial_layouts_DATASET_nSAMPLES_seedSEED.pkl
```

Use a fresh cache directory when changing dataset files or preprocessing. To reuse an existing research cache, point `--cache_dir` at its containing directory. Pickle files should come from a trusted local experiment.

Large benchmarks, external checkouts and caches are ignored by Git. Acquire benchmark files from their original providers; this source release does not redistribute them.
