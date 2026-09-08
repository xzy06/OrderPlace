# Third-party notices

## WireMask-BBO

OrderPlace's placement and experiment implementation is derived from the WireMask-BBO codebase. The original notice is retained in `LICENSE`:

> Copyright (c) 2023 lamda-bbo

The license is MIT. Original research-module attribution to Mo is retained in the source files.

## External integrations

EAPlace is an optional external loader for the selected BigBlue2/BigBlue4 macros. Its source, selection pickle files and datasets are not redistributed here. Ariane protobuf readers are also external. Obtain these components from their respective authors and follow their licenses.

MaskPlace is acknowledged as related placement work and a reference for the benchmark setup. No separate MaskPlace checkout is bundled in this distribution.

## Python dependencies and datasets

NumPy, SciPy, OpenCV, Matplotlib and optional LLM clients retain their own licenses. Dependencies are installed from the package index rather than vendored. Benchmark files are not included; the small fixture under `examples/toy_data` is synthetic.
