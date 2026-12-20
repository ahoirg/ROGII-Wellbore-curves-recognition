# Which changes mattered?

[Project overview](../README.md) · [Solution](solution.md) · [Submission log](#submission-log)

![Public and private scores of all 27 submissions with the largest gains annotated](figures/score_all.png)

The largest jumps came from improving curve identity and changing how proposals were selected. The drop at run 5 came from an incomplete export. Only 582 of the 1,000 wells were present. Rebuilding the complete file raised the public score from 0.4166 to 0.6782 with the same model.

## Where the first tracer failed

On 60 validation wells the early tracer scored **0.6337** even when it received the annotated pixels. Grouping the model's pixels by their true identities and discarding unrelated ink gave **0.9717**. Retaining distant ink as separate curves reduced this to **0.7755**. All three are diagnostic runs that used labels. They motivated identity embeddings, followed by explicit handling of extra curves.

## What the depth selector traded away

After the first editor, a second model could add or remove one curve per window. It used context from the full scan and its neighbours. On all 415 validation wells, weighted Curve-PQ rose from **0.879042 to 0.883393**. The public score rose from 0.8837 to 0.8862.

| Curve pieces across scored windows | Before | After | Change |
|---|---:|---:|---:|
| Missed | 4,109 | 4,614 | +505 |
| Spurious | 5,064 | 3,906 | −1,158 |
| Missed through merging | 2,148 | 2,518 | +370 |
| Missed through fragmentation | 312 | 293 | −19 |

The model removed enough extras to outweigh the increase in missed curves. The last two rows break down the first. The paired gain was +0.004351 with a 95% interval of +0.002586 to +0.006201 from 10,000 within-mode resamples of fixed predictions.

## How the final set was chosen

![Public and private scores from submissions 17 through 27](figures/score_last_days.png)

I first isolated two changes using the same parent without the RGBA-specific detector. On 415 wells, median fusion alone added 0.00057 and cutting at predicted section boundaries alone added 0.00077. Together they added 0.00134. The submission retained the separate RGBA branch.

| Final comparison | Local Curve-PQ | Gain over run 25 | Public Curve-PQ | Private Curve-PQ |
|---|---:|---:|---:|---:|
| 25 · Median fusion and cuts | 0.88496 | — | 0.8875 | 0.8937 |
| 26 · Five editors on RGB and wider fusion | 0.88652 | +0.00156 | 0.8896 | 0.8958 |
| 27 · Six editors on RGB and wider fusion | **0.88689** | **+0.00192** | **0.8899** | **0.8960** |

Gains use the original unrounded measurements. For the six-editor comparison, the paired 95% interval was +0.00113 to +0.00272. A preliminary five-editor comparison across all image types gained only 0.00022. Palette scans lost about 0.0072 on average. I chose RGB after reviewing the subgroups, so the interval understates selection uncertainty.

## What did not transfer

Training a whole-chart detector with a geometric loss improved its standalone window score by **0.0098** in the original comparison and **0.0068** in one matched resampled refit. Only the detector was retrained in that pair. One resampled pair is insufficient to estimate refit variability. Adding its candidates to the existing editor and depth selector changed full-well validation by **−0.0006**. It contributed as one of the six alternatives instead.

Complete pipeline refits were unavailable. The intervals above measure variation across wells with predictions held fixed. The validation set was reused during development, so small gains need independent confirmation.

## Submission log

All dates are in December 2026. **60** means an unweighted mean over the early subset. **415** means a weighted mean over batch 12, with out-of-fold predictions for models fitted there. The change in validation population at run 14 makes direct local comparisons across that boundary misleading. Runs 15 and 16 were reference experiments. The two bold rows were selected for final evaluation. The private leaderboard scored the other 700 test wells and was published after the deadline.

The second ConvNeXt detector is an additional whole-chart detector trained with equal loss weight per window and more frequent sampling of non-RGB scans.

| # | Date | Submission | Main change | Local | Scale | Public | Private |
|---:|---|---|---|---:|---|---:|---:|
| 1 | 12-08 | `59522452` | Organisers' baseline | 0.4348 | 60 | 0.4229 | 0.4511 |
| 2 | 12-08 | `59535956` | Custom U-Net, baseline tracer | 0.4817 | 60 | 0.4647 | 0.4980 |
| 3 | 12-08 | `59558333` | Skeleton tracer | 0.5156 | 60 | 0.5053 | 0.5305 |
| 4 | 12-09 | `59597146` | Embedding + run-graph tracer, pruning | 0.7223 | 60 | 0.6635 | 0.6773 |
| 5 | 12-10 | `59670068` | Longer training, incomplete file (582 wells) | 0.7334 | 60 | 0.4166 | 0.3912 |
| 6 | 12-10 | `59671987` | The same, complete | 0.7334 | 60 | 0.6782 | 0.6889 |
| 7 | 12-11 | `59692989` | Merge guard, piece pruning | — | — | 0.7233 | 0.7468 |
| 8 | 12-11 | `59719153` | Tracing in 6,400-row sections | 0.7873 | 60 | 0.7481 | 0.7785 |
| 9 | 12-11 | `59722086` | 16-d embedding | 0.7948 | 60 | 0.7523 | 0.7836 |
| 10 | 12-12 | `59762266` | ConvNeXt-small + GRU | 0.8050 | 60 | 0.7510 | 0.7864 |
| 11 | 12-13 | `59791414` | Six more epochs | 0.8107 | 60 | 0.7665 | 0.7974 |
| 12 | 12-13 | `59829646` | Copies for overlapping curves, by colour | 0.8239 | 60 | 0.7730 | 0.8098 |
| 13 | 12-14 | `59862340` | Copies chosen by a learned count | 0.8356 | 60 | 0.7809 | 0.8118 |
| 14 | 12-16 | `59958754` | Colour tracks, models refitted on 415 wells | 0.8201 | 415 | 0.8005 | 0.8322 |
| 15 | 12-16 | `59980629` | Public package of M. Varfolomeev, unchanged (reference only) | — | — | 0.8545 | 0.8623 |
| 16 | 12-16 | `59982449` | Public package merged with my traces (reference only) | — | — | 0.8574 | 0.8637 |
| 17 | 12-17 | `60022664` | Retrained detectors and learned editor | 0.8678 | 415 | 0.8707 | 0.8786 |
| 18 | 12-17 | `60032258` | + ConvNeXt detector | 0.8778 | 415 | 0.8830 | 0.8890 |
| 19 | 12-18 | `60082298` | y shift of 0.5 px | 0.8786 | 415 | 0.8836 | 0.8899 |
| 20 | 12-19 | `60088884` | Cubic resampling | 0.8790 | 415 | 0.8837 | 0.8900 |
| 21 | 12-19 | `60115173` | Depth selector | 0.8834 | 415 | 0.8862 | 0.8928 |
| 22 | 12-19 | `60125169` | Second ConvNeXt detector on long scans | 0.8845 | 415 | 0.8855 | 0.8942 |
| 23 | 12-19 | `60125201` | Second ConvNeXt detector on RGBA only | 0.8837 | 415 | 0.8863 | 0.8928 |
| 24 | 12-19 | `60128504` | Second ConvNeXt detector by an uncertainty rule | 0.8851 | 415 | 0.8857 | 0.8937 |
| **25** | 12-20 | **`60144248`** | **Median shape, joint cuts (final 2)** | **0.8850** | 415 | **0.8875** | **0.8937** |
| 26 | 12-20 | `60173480` | Consensus of five editors | 0.8865 | 415 | 0.8896 | 0.8958 |
| **27** | 12-20 | **`60174544`** | **Consensus of six editors (final 1)** | **0.8869** | 415 | **0.8899** | **0.8960** |
