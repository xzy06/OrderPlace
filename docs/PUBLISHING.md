# Publishing this source distribution

Use the **OrderPlace directory as the repository root**. The surrounding research workspace is not part of the public distribution.

## Local verification

```bash
python -m unittest discover -s tests -v
python scripts/smoke_test.py
```

The tests use the synthetic fixture and temporary directories. Real benchmarks, caches and historical results are not required.

## Source archive

```bash
python scripts/build_release.py
```

This writes `OrderPlace-public.zip` and its `.sha256` checksum next to the project directory. The builder uses an explicit allowlist of source, documentation, configuration and synthetic example files. It excludes environments, credentials, bytecode, downloaded datasets and generated experiment directories. Use `--output /path/to/new-release.zip` for another destination. Existing archives are not overwritten.

## GitHub repository

Create an empty repository in your GitHub account. From the OrderPlace directory:

```bash
git init -b main
git add .
git status --short
git commit -m "Prepare OrderPlace public source release"
git remote add origin https://github.com/YOUR_USERNAME/OrderPlace.git
git push -u origin main
```

Replace `YOUR_USERNAME` with the repository owner. These commands are instructions; the preparation process does not create a remote repository or publish files.

Suggested description:

> OrderPlace: proxy-guided LLM evolution for discovering macro placement ordering strategies.

Suggested topics: `macro-placement`, `vlsi`, `physical-design`, `large-language-models`, `evolutionary-computation`.

The README includes the paper link and BibTeX; `CITATION.cff` supplies GitHub citation metadata. The included workflow runs offline tests on Linux with Python 3.10 and 3.12 after a push. Keep the upstream MIT license and attribution files in the repository.
