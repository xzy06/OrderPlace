# Public distribution notes

This directory is an independent public-source distribution of the OrderPlace research implementation. The working research directory and its experiment outputs are not modified.

## Packaging changes

- Added English and Chinese READMEs, dataset/experiment/API documentation, and the supplied arXiv paper link.
- Preserved the upstream MIT license and source attribution.
- Replaced machine-specific benchmark paths with environment variables and optional CLI flags in `paths.py`.
- Made EAPlace's external checkout location configurable in parent and worker processes.
- Moved default initial-layout cache locations into `.cache/orderplace`.
- Adapted offline mock responses to the complete-class format consumed by the current search interface, retaining their priority formulas.
- Removed a disabled personal export example, obsolete startup examples and one redundant file open.
- Added dependency ranges, a synthetic example, offline integration validation, Git ignore rules and a CI workflow.

The ordering formulas, search selection, greedy placement algorithms, numerical grid values, Superblue processing and EA acceptance rules are retained. This packaging task does not revise the research algorithms or reassess their configuration.

## Excluded from the source distribution

Benchmark files, real layout caches, historical populations/results, logs, notebook outputs, reviewer responses, local environment files and API credentials are excluded. The source tree contains only the small synthetic fixture as sample data. Existing research strategy files can be supplied separately through the documented population replay interface.

## Paper metadata

The paper title, author list and publication date were verified against the citation metadata at https://arxiv.org/abs/2606.08904. README.md includes BibTeX and CITATION.cff declares the paper as the preferred citation.

## Validation

Run `python scripts/smoke_test.py` and `python -m unittest discover -s tests -v` from the repository root. These checks use temporary directories and require no real benchmark or LLM account. The smoke test exercises search, serialization and custom-strategy EA replay.

Optional EAPlace/Ariane integrations and live LLM calls require external resources and are not covered by the offline test.

The supplied public copy passed the offline search/replay smoke test and all four
entrypoint integration tests locally. Python syntax, local Markdown links,
citation/workflow YAML, personal-path patterns and credential patterns were also
checked. The numerical grid configuration and built-in strategy module match the
research source byte-for-byte. See [PUBLISHING.md](PUBLISHING.md) for archive and
GitHub upload instructions.
