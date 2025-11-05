import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load and preprocess MNIST dataset

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)) # normalize to mean, std of MNIST
])

# load training dataset
train_dataset = torchvision.datasets.MNIST(
    root = './data',
    train = True,
    transform = transform,
    download = True
)

# load test dataset
test_dataset = torchvision.datasets.MNIST(
    root = './data',
    train = False,
    transform = transform,
    download = True
)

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



