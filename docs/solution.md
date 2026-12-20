# Following curves through a scanned well log

[Project overview](../README.md) · [Experiments and scores](experiments.md)

A well log plots a measurement horizontally against depth. On paper, two measurements may run together for thousands of rows before separating again. Treating every connected patch of ink as one object can merge the two curves. Conversely, following only uninterrupted strokes can turn a dashed line into dozens of predictions.

The competition evaluated separate polylines inside annotated regions. Curve-PQ matches predicted and labelled pieces one to one in windows of 1,600 rows. It uses a four-pixel tolerance, requires a pair F-score of at least 0.5 and discards pieces shorter than 50 pixels. A real line that the annotator skipped can still count as an extra prediction.

## 1. Predict pixels and identity

I trained a [U-Net](../src/rogii_tracing/segmentation/model.py) on 512-pixel crops. A ConvNeXt-Small encoder extracts visual features. A bidirectional GRU processes each column of the lowest-resolution feature map along depth, which lets the network use evidence above and below each point.

The model predicts a foreground mask, local direction, a 16-dimensional identity embedding and an offset towards the nearest centreline. The [training losses](../src/rogii_tracing/segmentation/losses.py) pull embeddings from one curve together and push neighbouring curves apart. The [target builder](../src/rogii_tracing/segmentation/targets.py) identifies ambiguous pixels near crossings, where a single instance ID may hide a second curve.

## 2. Limit how far a wrong join can spread

The [early skeleton decoder](../src/rogii_tracing/tracing/skeleton.py) splits the centreline at junctions and pairs branches by direction. This is the decoder in the runnable example.

In the final runs, an external [run-graph decoder](../THIRD_PARTY.md) linked horizontal runs of foreground pixels using their embeddings. A guard rejected joins between tracks that stayed apart for several consecutive depth samples.

I decoded long scans in sections of roughly 6,400 rows with 256 extra rows on each side. The [stitcher](../src/rogii_tracing/tracing/depth.py) scores pairs in the shared band and uses one-to-one assignment, accepting matches at F ≥ 0.65. The public example code connects this stitcher to the skeleton decoder. The original pipeline also pruned weak pieces and used ink colour and predicted multiplicity to separate overlapping tracks.

## 3. Propose alternatives and learn when to use them

The original pipeline combined lane detectors with two whole-chart models. The [ResNet detector](../src/rogii_tracing/detection/whole.py) and [ConvNeXt variant](../src/rogii_tracing/detection/convnext.py) each predict up to 24 trajectories per window. Each trajectory has an x position and visibility at 400 depths. A sharp input channel group preserves faint strokes alongside the resized RGB image.

The [editor](../src/rogii_tracing/postprocessing/editor.py) evaluates additions, removals and replacements. Its features include overlap, nearest-neighbour distance, support across detectors and continuity at window boundaries. During training, an action receives a target proportional to the change in one-to-one matching quality. At inference, LightGBM regressors score the actions and the editor takes the best one above the threshold. The released module accepts a prediction function so the decision loop can be tested independently.

The largest public gain at this stage came from moving beyond the initial traced lists. The public score rose from **0.8005** to **0.8707** with the first detector pair and editor, then to **0.8830** after adding the ConvNeXt detector.

## 4. Choose whole sets and refine their shape

A second selector considered one optional addition or removal using neighbouring windows and well-level context. For RGB scans I then compared six versions of the edited set in each window.

- Three used the base editor, an average across four seeds and a larger editor.
- Three added proposals from an alternative detector, a curve refiner or a detector trained with a [geometric objective](../src/rogii_tracing/detection/geometry.py).

[Consensus](../src/rogii_tracing/postprocessing/consensus.py) chooses the complete set with the highest mean pairwise agreement. This fast comparison uses same-row overlap. The official evaluation measures two-dimensional distances.

On RGB and palette scans, [median fusion](../src/rogii_tracing/postprocessing/fusion.py) refines a selected line using the best matching proposal from each other source at overlap ≥ 0.8. Each source contributes at most one vote. A missing interval on the selected line stays missing. The last stage cuts curves at predicted section boundaries using [image features](../src/rogii_tracing/postprocessing/sections.py) such as changes in grid alignment.

## Validation and final selections

The neural networks trained on batches 1–11. The selection models used five folds grouped by well on batch 12. I weighted the four represented image types in proportion to their frequency in the test set. Four grayscale test scans had no direct validation counterpart.

| Scan type | Validation wells | Median fusion and cuts | Six editors and wider fusion |
|---|---:|---:|---:|
| RGB | 329 | 0.8973 | 0.9001 |
| RGBA | 30 | 0.9402 | 0.9402 |
| Palette | 25 | 0.8391 | 0.8407 |
| Black and white | 31 | 0.8777 | 0.8777 |
| **Weighted local score** | **415** | **0.8850** | **0.8869** |
| **Public leaderboard** | **300** | **0.8875** | **0.8899** |
| **Private leaderboard** | **700** | **0.8937** | **0.8960** |

I selected both runs for final evaluation. The alternative without consensus preserved a simpler decision rule in case the RGB-specific choice did not generalise. The six-editor run gave the final private score of 0.8960, 66th of 725 teams. The [experiment log](experiments.md) explains the uncertainty and the effect on missed and spurious curves.
