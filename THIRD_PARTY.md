# Sources and attribution

The repository uses the [Apache License 2.0](LICENSE). The sources of the adapted code below use the same license.

## Included detector code

[whole.py](src/rogii_tracing/detection/whole.py) and [windows.py](src/rogii_tracing/detection/windows.py) contain code adapted from the `05_detectors` directory of Matvey Varfolomeev’s [ROGII Curve-PQ package](https://www.kaggle.com/datasets/matveyvarfolomeev/rogii-curve-pq-08545-inference). The author released the original detector code under Apache 2.0. These portions retain the [Apache License 2.0](LICENSE) and the [upstream notice](licenses/detector-NOTICE.txt).

- `whole.py` combines the trajectory detector and encoder definitions, separates the shared prediction heads, and adds optional window weighting. Package imports and formatting were adjusted.
- `windows.py` extracts image features and target construction from the original preparation script. Dataset-specific commands were removed.
- [ConvNeXt integration](src/rogii_tracing/detection/convnext.py) reuses the query heads with the segmentation model and adapts the input blend and key projection.
- The [geometric objective](src/rogii_tracing/detection/geometry.py) uses the detector’s target smoothing and position loss and adapts parts of its matching and loss code.

The upstream notice refers to artifacts in the original package. This repository contains no pretrained weights.

## Included baseline code

The [skeleton tracer](src/rogii_tracing/tracing/skeleton.py) adapts parts of the skeleton graph construction and gap search from the organisers’ [baseline notebook](https://www.kaggle.com/code/asimandia/rogii-baseline-unet-2gpu-local), released under Apache 2.0. Junction pairing, branch absorption, wrap-around jumps and the parallel-trace guard were added.

## Research and data

- Simon Makumi’s [U-Net and pixel embeddings notebook](https://www.kaggle.com/code/mufasasimon/rogii-u-net-pixel-embeddings-lb-0-5999?scriptVersionId=375944065) supplied the run-graph decoder for the competition experiments. That notebook and its decoder are external. The example uses the earlier [skeleton tracer](src/rogii_tracing/tracing/skeleton.py).
- [Aeterna Data AI ML Research and Moran Zavdi](https://github.com/Aeterna-Data-AI-ML-Research/ROGII-Wellbore-curves-recognition) informed the guard against merging parallel curves and the use of overlapping depth sections.
- Matvey Varfolomeev’s [risk-aware curve editing notebook](https://www.kaggle.com/code/matveyvarfolomeev/rogii-curve-pq-risk-aware-curve-editing) motivated the comparison of candidate edits. The two public-package reference submissions are marked in the [experiment log](docs/experiments.md).
- ROGII and the [competition organisers](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing/data) provided the scans, annotations and evaluation metric. The examples generate their own inputs. No competition images, labels or official metric source are redistributed.
