import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
import os

# Define the CNN model with more layers to capture spatial hierarchies
class CNNModel(nn.Module):
    """
    CNN model for binary classification with spatial hierarchy learning.
    Includes resizing, normalization, and augmentation to enhance robustness.
    """
    def __init__(self):
        super(CNNModel, self).__init__()
        
        # Convolutional layers with max pooling
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.pool4 = nn.MaxPool2d(2, 2)
        
        # Fully connected layers
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(256 * 8 * 8, 512)  # 128/2/2/2/2 = 8
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, 1)
        
        # Activation functions
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # Conv block 1
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        
        # Conv block 2
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        
        # Conv block 3
        x = self.relu(self.conv3(x))
        x = self.pool3(x)
        
        # Conv block 4
        x = self.relu(self.conv4(x))
        x = self.pool4(x)
        
        # Fully connected layers
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.sigmoid(self.fc2(x))
        
        return x


def create_cnn_model():
    """Create and return the CNN model."""
    return CNNModel()


# Path to training data
traindata_dir = 'C:/JatinkRai/patternmatch/projects/UpdatedCode/datasets/images/'

# Data preparation with augmentation and normalization
train_transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], 
                        std=[0.5, 0.5, 0.5])
])

# Load dataset
try:
    train_dataset = ImageFolder(root=traindata_dir, transform=train_transforms)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    
    # Model training
    trainmodeloutput_dir = 'C:\\JatinkRai\\patternmatch\\projects\\UpdatedCode\\ModelCNN\\CNNModelOutput'
    trainmodeloutput_filename = 'retinal_cnn_model_SIUC.pth'
    
    # Create output directory if it doesn't exist
    os.makedirs(trainmodeloutput_dir, exist_ok=True)
    
    trainmodel_fileSavePath = os.path.join(trainmodeloutput_dir, trainmodeloutput_filename)
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize model
    model = create_cnn_model().to(device)
    
    # Loss function and optimizer
    criterion = nn.BCELoss()  # Binary Cross Entropy Loss (sigmoid already applied in model)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    epochs = 5
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)  # Convert to float and reshape
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # Calculate accuracy
            predicted = (outputs > 0.5).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
        
        epoch_loss = running_loss / len(train_loader)
        epoch_accuracy = 100 * correct / total
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_accuracy:.2f}%")
    
    # Save model
    torch.save(model.state_dict(), trainmodel_fileSavePath)
    print(f"Model saved to: {trainmodel_fileSavePath}")
    
except Exception as e:
    print(f"An error occurred during model training: {e}")
else:
    print("Model trained and saved successfully.")
finally:
    print("Model training process is complete.")
