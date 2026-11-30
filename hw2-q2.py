#!/usr/bin/env python

# Deep Learning Homework 2

import argparse
from copy import deepcopy

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import pyplot as plt
import numpy as np

import utils


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        maxpool=True,
        batch_norm=True,
        dropout=0.1
    ):
        super().__init__()

        # Camada de convolução
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )

        # Batch Normalization (opcional)
        self.batch_norm = nn.BatchNorm2d(out_channels) if batch_norm else nn.Identity()

        # Função de ativação
        self.activation = nn.ReLU()

        # Max Pooling (opcional)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2) if maxpool else nn.Identity()

        # Dropout
        self.dropout = nn.Dropout2d(p=dropout)

    def forward(self, x):
        x = self.conv(x)
        x = self.batch_norm(x)  # Batch Normalization
        x = self.activation(x)
        x = self.maxpool(x)     # Max Pooling
        x = self.dropout(x)
        return x




class CNN(nn.Module):
    def __init__(self, dropout_prob=0.1, maxpool=True, batch_norm=True, conv_bias=True):
        super(CNN, self).__init__()
        channels = [3, 32, 64, 128]

        # Blocos convolucionais
        self.conv_blocks = nn.Sequential(
            ConvBlock(channels[0], channels[1], maxpool=maxpool, batch_norm=batch_norm),
            ConvBlock(channels[1], channels[2], maxpool=maxpool, batch_norm=batch_norm),
            ConvBlock(channels[2], channels[3], maxpool=maxpool, batch_norm=batch_norm)
        )

        # Global Average Pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # MLP com Batch Normalization
        self.fc1 = nn.Linear(128, 1024)
        self.bn1 = nn.BatchNorm1d(1024) if batch_norm else nn.Identity()
        self.fc2 = nn.Linear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512) if batch_norm else nn.Identity()
        self.fc3 = nn.Linear(512, 6)  # Número de classes

        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(self, x):
        # The course NPZ stores channel-last RGB images before flattening.
        x = x.reshape(-1, 48, 48, 3).permute(0, 3, 1, 2)

        # Passar pelos blocos convolucionais
        x = self.conv_blocks(x)

        # Global Average Pooling
        x = self.global_avg_pool(x)

        # Achatar para o MLP
        x = x.view(x.size(0), -1)

        # Passar pelo MLP
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.fc3(x)
        return F.log_softmax(x, dim=1)

 

def train_batch(X, y, model, optimizer, criterion, **kwargs):
    """
    X (n_examples x n_features)
    y (n_examples): gold labels
    model: a PyTorch defined model
    optimizer: optimizer used in gradient step
    criterion: loss function
    """
    optimizer.zero_grad()
    out = model(X, **kwargs)
    loss = criterion(out, y)
    loss.backward()
    optimizer.step()
    return loss.item()


def predict(model, X, return_scores=True):
    """X (n_examples x n_features)"""
    scores = model(X)  # (n_examples x n_classes)
    predicted_labels = scores.argmax(dim=-1)  # (n_examples)

    if return_scores:
        return predicted_labels, scores
    else:
        return predicted_labels


def evaluate(model, X, y, criterion, batch_size=128):
    """
    X (n_examples x n_features)
    y (n_examples): gold labels
    """
    model.eval()
    correct = 0
    loss_sum = 0.0
    device = next(model.parameters()).device
    with torch.inference_mode():
        for images, labels in zip(X.split(batch_size), y.split(batch_size)):
            images, labels = images.to(device), labels.to(device)
            predictions, scores = predict(model, images, return_scores=True)
            correct += (labels == predictions).sum().item()
            loss_sum += criterion(scores, labels).item() * labels.numel()
    return correct / y.numel(), loss_sum / y.numel()


def plot(epochs, plottable, ylabel='', name=''):
    plt.figure()#plt.clf()
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.plot(epochs, plottable)
    plt.savefig('%s.pdf' % (name), bbox_inches='tight')


def get_number_trainable_params(model):
    """
    Retorna o número total de parâmetros treináveis no modelo.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def plot_file_name_sufix(opt, exlude):
    """
    opt : options from argument parser
    exlude : set of variable names to exlude from the sufix (e.g. "device")

    """
    return '-'.join([str(value) for name, value in vars(opt).items() if name not in exlude])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-epochs', default=40, type=int,
                        help="""Number of epochs to train for. You should not
                        need to change this value for your plots.""")
    parser.add_argument('-batch_size', default=8, type=int,
                        help="Size of training batch.")
    parser.add_argument('-learning_rate', type=float, default=0.01,
                        help="""Learning rate for parameter updates""")
    parser.add_argument('-l2_decay', type=float, default=0)
    parser.add_argument('-dropout', type=float, default=0.1)
    parser.add_argument('-optimizer',
                        choices=['sgd', 'adam'], default='sgd')
    parser.add_argument('-no_maxpool', action='store_true')
    parser.add_argument('-no_batch_norm', action='store_true')
    parser.add_argument('-cosine_lr', action='store_true', help='Decay the learning rate over training.')
    parser.add_argument('-data_path', type=str, default='intel_landscapes.npz',)
    parser.add_argument('-device', choices=['cpu', 'cuda', 'mps'], default='cpu')

    opt = parser.parse_args()
    if opt.epochs < 1 or opt.batch_size < 2:
        parser.error("epochs must be positive and batch size must be at least 2")

    # Setting seed for reproducibility
    utils.configure_seed(seed=42)

    # Load data
    data = utils.load_dataset(data_path=opt.data_path)
    dataset = utils.ClassificationDataset(data)
    train_dataloader = DataLoader(
        dataset, batch_size=opt.batch_size, shuffle=True)
    dev_X, dev_y = dataset.dev_X, dataset.dev_y
    test_X, test_y = dataset.test_X, dataset.test_y

    # initialize the model
    model = CNN(
        opt.dropout,
        maxpool=not opt.no_maxpool,
        batch_norm=not opt.no_batch_norm
    ).to(opt.device)

    # get an optimizer
    optims = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}

    optim_cls = optims[opt.optimizer]
    optimizer = optim_cls(
        model.parameters(), lr=opt.learning_rate, weight_decay=opt.l2_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.epochs) if opt.cosine_lr else None

    # get a loss criterion
    criterion = nn.NLLLoss()

    # training loop
    epochs = np.arange(1, opt.epochs + 1)
    train_mean_losses = []
    valid_accs = []
    best_validation = -1.0
    best_state = None
    for ii in epochs:
        print('\nTraining epoch {}'.format(ii))
        model.train()
        train_losses = []
        for X_batch, y_batch in train_dataloader:
            X_batch = X_batch.to(opt.device)
            y_batch = y_batch.to(opt.device)
            loss = train_batch(
                X_batch, y_batch, model, optimizer, criterion)
            train_losses.append(loss)

        mean_loss = torch.tensor(train_losses).mean().item()
        print('Training loss: %.4f' % (mean_loss))

        train_mean_losses.append(mean_loss)
        val_acc, val_loss = evaluate(model, dev_X, dev_y, criterion)
        valid_accs.append(val_acc)
        if val_acc > best_validation:
            best_validation = val_acc
            best_state = deepcopy(model.state_dict())
        print("Valid loss: %.4f" % val_loss)
        print('Valid acc: %.4f' % val_acc)
        if scheduler is not None:
            scheduler.step()

    model.load_state_dict(best_state)
    test_acc, _ = evaluate(model, test_X, test_y, criterion)
    test_acc_perc = test_acc * 100
    test_acc_str = '%.2f' % test_acc_perc
    print('Final Test acc: %.4f' % test_acc)
    # plot
    sufix = plot_file_name_sufix(opt, exlude={'data_path', 'device'})

    plot(epochs, train_mean_losses, ylabel='Loss', name='CNN-3-train-loss-{}-{}'.format(sufix, test_acc_str))
    plot(epochs, valid_accs, ylabel='Accuracy', name='CNN-3-valid-accuracy-{}-{}'.format(sufix, test_acc_str))

    print('Number of trainable parameters: ', get_number_trainable_params(model))

if __name__ == '__main__':
    main()
