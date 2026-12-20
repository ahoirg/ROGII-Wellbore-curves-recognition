# ROGII Wellbore Curve Tracing

Digitising scanned well logs means following each measurement as a separate line, even when two lines cross or the ink disappears. This repository presents my solution to the [ROGII Wellbore curves recognition competition](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing) on Kaggle.

**0.8899 public Curve-PQ** · **0.8869 weighted validation Curve-PQ** · **415 validation wells**

![A synthetic well log and seven traced curves with a magnified view of a crossing](./docs/figures/hero.png)

## What improved the score

The biggest early error was grouping pixels into the wrong curves. I trained a U-Net to predict a vector for each foreground pixel so that a tracer could distinguish neighbouring lines. I then combined those traces with whole-chart and lane detectors. A LightGBM model estimated when adding, removing or replacing a curve would improve the score.

![Public scores of all 27 submissions, rising from 0.4229 to 0.8899](docs/figures/score_all.png)

| Milestone | Public Curve-PQ |
|---|---:|
| Organisers’ baseline | 0.4229 |
| Identity embeddings, run-graph tracing and pruning | 0.6635 |
| Colour tracks and overlap counts | 0.8005 |
| Learned editing with ResNet and ConvNeXt detectors | 0.8830 |
| Depth context, median fusion and section cuts | 0.8875 |
| Six-editor consensus on RGB scans and wider fusion | **0.8899** |

The public leaderboard covered 300 wells. Validation used batch 12, weighted by scan type. The [solution](docs/solution.md) explains the final pipeline. The [experiment notes](docs/experiments.md) cover all 27 submissions, error analysis and ideas that failed.

## Run a small example

> [!TIP]
> **Everything below runs on a CPU with synthetic data.**
> - No Kaggle account
> - No model weights to download
> - No competition files

**1. Install.** Use Python 3.12 in a virtual environment and run this from the repository root.

```bash
python -m pip install -e ".[dev]"
```

**2. Pick something to run.**

| Command | What you get |
|---|---|
| `python -m examples.hero` | The [well log figure](docs/figures/hero.png) at the top of this page, redrawn with a fixed seed |
| `python -m examples.trace --output outputs/tracing.png` | A three-panel figure from the [smaller example](examples/trace.py), with **three curves and one gap** recovered |
| `python -m pytest -q` | The full test suite |

**3. Explore the notebooks.**

| Walkthrough | What to try |
|---|---|
| [Segmentation and tracing](notebooks/01_segmentation.ipynb) | Train a small network for one step and follow two crossing lines. |
| [Geometry and curve selection](notebooks/02_curve_selection.ipynb) | Compare distance measures, select one of six curve sets and refine its shape. |

Open the notebooks in Jupyter with the same environment. For a local notebook server, install `jupyterlab` with `python -m pip install jupyterlab` and start `python -m jupyterlab`. Each notebook runs independently from the first cell.

## Scope and credits

This is a selection of [segmentation](src/rogii_tracing/segmentation), [tracing](src/rogii_tracing/tracing), [detection](src/rogii_tracing/detection) and [post-processing](src/rogii_tracing/postprocessing) code. The original runs used Colab, Kaggle and local CPU jobs. Reproducing the leaderboard entries also requires omitted checkpoints, intermediate predictions, the external run-graph decoder and fitted selection models.

Copyright 2026 ahoirg. This repository is released under the [Apache License 2.0](LICENSE). See the [notice](NOTICE) and the [third-party credits](THIRD_PARTY.md) for adapted code and research sources.
