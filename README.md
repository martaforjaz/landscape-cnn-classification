# Landscape Classification with CNNs

Landscape classes can share colors and local textures. Convolutional networks can learn spatial patterns that help separate visually similar scenes.

## Project

Trained PyTorch CNNs on a six-class landscape dataset of 17,034 images. Compared regularization and architectural choices including dropout, batch normalization, and global average pooling. The course CV reports 83.55% test accuracy. Coursework at Instituto Superior Técnico, completed with João Leitão.

## Reproduce

Install dependencies with `python -m pip install -r requirements.txt`. Run `python hw2-q2.py --help` to inspect the original entry point. Training requires the landscape dataset expected by `utils.py`. The reported result has not been rerun.

## Reported results

![Coursework metrics](figures/course-results.png)

The figure summarizes the original reported scores.
