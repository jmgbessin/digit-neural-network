# core pytorch library: tensors, neural nets
import torch
import torch.nn as nn
import torch.optim as optim
# utilities for datasets and image transformations
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# image transformation pipeline
transform = transforms.Compose([
    # converts an image or numpy array to pytorch tensor
    transforms.ToTensor(),
    # Normalization of pixel values to precalculated mean & std of MNIST
    transforms.Normalize((0.1307,), (0.3081,))
])

# load training dataset - 60 000 images
# datasets are objects similar to lists of (image_tensor, label) pairs
train_dataset = torchvision.datasets.MNIST(
    # directory where the dataset will be stored
    root = './data',
    # specifies training vs test set
    train = True,
    # applies the transformation pipeline
    transform = transform,
    # downloads the dataset if it is not already in the specified folder
    download = True
)

# load test dataset - 10 000 images
test_dataset = torchvision.datasets.MNIST(
    root = './data',
    train = False,
    transform = transform,
    download = True
)

# dataloaders efficiently organize datasets into batches
# batches are organized by shuffling for testing - this avoids bias and overfitting
batch_size = 64
train_loader = torch.utils.data.DataLoader(
    dataset = train_dataset,
    batch_size = batch_size,
    shuffle = True
)
test_loader = torch.utils.data.DataLoader(
    dataset = test_dataset,
    batch_size = batch_size,
    shuffle = False
)



