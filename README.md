# Landscape Classification with CNNs

Landscape classes can share colors and local textures. Convolutional networks can learn spatial patterns that help separate visually similar scenes.

## Project

Trained PyTorch CNNs on a six-class landscape dataset of 17,034 images. Compared regularization and architectural choices including dropout, batch normalization, and global average pooling. The course CV reports 83.55% test accuracy. Coursework at Instituto Superior Técnico, completed with João Leitão.

## Reproduce

Download the [course landscape dataset](https://drive.google.com/file/d/16AzJIrmra4qWdY7wU9N1ew4bwadmNt4j/view), save it as `intel_landscapes.npz`, and run:

```sh
python -m pip install -r requirements.txt
python hw2-q2.py -epochs 3 -batch_size 64 -optimizer adam -learning_rate 0.001 -data_path intel_landscapes.npz
```

The updated model restores spatial RGB channel layout before convolution and evaluates in bounded batches. Loss is averaged separately for each epoch. The verified three-epoch run on the original split reached **71.80% test accuracy**. The figure below records the **83.55%** reported in the original coursework, which used a different setup.

## Reported results

![Coursework metrics](figures/course-results.png)

The figure summarizes the original reported scores.

### Verification run

![Accuracy by epoch on the original course split](figures/verification.png)

[Vector figure](figures/verification.pdf)

## Example and metrics

![Visual example and verification metrics](figures/example-and-metrics.svg)

Panel A shows a single example from the linked course dataset. Panel B reports the short verification run on the original split. [Vector PDF](figures/example-and-metrics.pdf). Figures follow [figures4papers](https://github.com/ChenLiu-1996/figures4papers) conventions.
