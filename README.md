# Landscape Classification with CNNs

I built this project with João Leitão for Deep Learning at Instituto Superior Técnico. Our goal was to classify six types of landscapes with PyTorch CNNs and compare design choices such as dropout and batch normalization. We reported **83.55%** test accuracy in the original coursework. My updated model reached **85.70%** on the course test split.

## Project

We trained PyTorch CNNs on a six-class landscape dataset of 17,034 images. We compared regularization and architectural choices including dropout, batch normalization, and global average pooling. We reported in the coursework 83.55% test accuracy.

## Reproduce

Download the [course landscape dataset](https://drive.google.com/file/d/16AzJIrmra4qWdY7wU9N1ew4bwadmNt4j/view), save it as `intel_landscapes.npz`, and run:

```sh
python -m pip install -r requirements.txt
python hw2-q2.py -epochs 20 -batch_size 64 -optimizer adam -learning_rate 0.001 -cosine_lr -data_path intel_landscapes.npz
```

I restore the RGB channel layout before convolution, evaluate in bounded batches, and average loss separately for each epoch. With cosine learning-rate decay over 20 epochs, I selected the checkpoint with the highest validation accuracy (**85.97%**) and obtained **85.70%** on the test split. My previous three-epoch run reached **71.80%**. The figure below records the **83.55%** reported in the original coursework, which used a different setup.

## Reported results

![Coursework metrics](figures/course-results.png)

The figure summarizes the original reported scores.

### Verification run

![Accuracy by epoch on the original course split](figures/verification.png)

[Vector figure](figures/verification.pdf)

## Example and metrics

![Visual example and verification metrics](figures/example-and-metrics.svg)

Panel A shows a single example from the linked course dataset. Panel B shows validation and test accuracy for the selected 20-epoch checkpoint. [Vector PDF](figures/example-and-metrics.pdf). Figures follow [figures4papers](https://github.com/ChenLiu-1996/figures4papers) conventions.
