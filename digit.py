# core pytorch library: tensors, neural nets
import torch
import torch.nn as nn
import torch.optim as optim
# utilities for datasets and image transformations
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# Nvidia gpu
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


# inherits from torch.nn.Module, base class for all PyTorch models
class MLP(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, num_classes):
        """
        Initialize the MLP model
        
        Args:
            input_size (int): Size of the input features
            hidden_size1 (int): Size of the first hidden layer
            hidden_size2 (int): Size of the second hidden layer
            num_classes (int): Number of output classes
        """
        
        super(MLP, self).__init__()
        
        # Input layer to first hidden layer with ReLU activation
        self.layer1 = nn.Sequential(
            nn.Linear(input_size, hidden_size1),
            nn.ReLU()
        )
        # First hidden layer to second hidden layer with ReLU activation
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_size1, hidden_size2),
            nn.ReLU()
        )
        # Second hidden layer to output layer
        self.output_layer = nn.Linear(hidden_size2, num_classes)
        
    # pytorch expects this function to be called forward
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, input_size]
            
        Returns:
            torch.Tensor: Output tensor of shape [batch_size, num_classes]
        """
        
        batch_size, _, height, width = x.shape
        
        # Reshape x from [batch_size, 1, 28, 28] to [batch_size, 784]
        # can use reshape, view, or flatten
        reshaped = x.reshape(batch_size, height*width)
        # viewed = x.view(batch_size, height * width)
        # flattened = torch.flatten(x, start_dim = 1)
        
        # nn.Sequential or nn.Linear seem to take a tensor as argument
        l1 = self.layer1(reshaped)
        l2 = self.layer2(l1)
        out = self.output_layer(l2)
        
        return out
    
# MNIST images are 28x28 pixels
input_size = 28 * 28
hidden_size1 = 256
hidden_size2 = 128
num_classes = 10
num_epochs = 5
learning_rate = 0.001

model = MLP(input_size, hidden_size1, hidden_size2, num_classes).to(device)

# measures model loss: comparison of output with expected labels
criterion = nn.CrossEntropyLoss()
# updates model weights to minimize the loss using adaptive learning rates
optimizer = optim.Adam(model.parameters(), lr = learning_rate)

def train_model(model, train_loader, criterion, optimizer, num_epochs):
    """
    Train the model.
    
    Args:
        model (nn.Module): the neural network model
        train_loader (DataLoader): DataLoader for training data
        criterion: Loss function
        optimizer: Optimization algorithm
        num_epochs (int): Number of training epochs
        
    Returns:
        List: Training losses for each epoch
    """
    
    # Set the model to training mode
    model.train()
    
    # keep track of losses per epoch
    train_losses = []
    
    for epoch in range(num_epochs):
        running_loss = 0.0
        
        # train loader is a list of tuple tensors: image tensors and label tensors
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            # Clear old gradients
            optimizer.zero_grad()
            
            # forward pass
            output = model(images)
            
            # Calculate Loss
            loss = criterion(output, labels)
            
            # Backpropagation
            loss.backward()
            
            # Update weights
            optimizer.step()
            
            running_loss += loss.item()
            
            # Print statistics every 100 batches
            if (i + 1) % 100 == 0:
                print(f'Epoch [{epoch + 1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')
                
        # Average loss for the epoch - running loss adds up for each batch
        epoch_loss = running_loss / len(train_loader)
        train_losses.append(epoch_loss)
        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {epoch_loss:.4f}')
        
    return train_losses

train_losses = train_model(model, train_loader, criterion, optimizer, num_epochs)

def evaluate_model(model, test_loader):
    """
    Evaluate the model on the test data
    
    Args:
        model (nn.Module): the neural network model
        test_loader (Dataloader): Dataloader for test data
        
    Returns:
        float: Accuracy of the model on the test data
    """
    
    # set model to evaluation mode
    # important because specific layers - that I don't use - behave differently
    # in training vs testing
    model.eval()
    
    correct = 0
    total = 0
    
    # without this statement, pytorch computes gradients during forward pass
    # operations like matrix multiplications are still run during forward pass
    # but they are not tracked in order to produce a gradient
    # this saves memory
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            # forward pass
            out = model(images)
            
            # predicted labels - ditches value and retains index
            _, predicted = torch.max(out.data, 1)
            
            total += labels.size(0)
            # item converts number from sum() to plain python scalar
            correct += (predicted == labels).sum().item()
            
    accuracy = 100 * correct / total
    print(f'Test Accuracy: {accuracy:.2f}%')
    return accuracy

evaluate_model(model, test_loader=test_loader)
        
