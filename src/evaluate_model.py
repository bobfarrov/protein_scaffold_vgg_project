import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import os

# Paths
data_dir = "images_clustered"  # Path to clustered images
model_path = "models/vgg_epoch_5.pth"  # Final trained model
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Image transformations (same as used for training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load the test dataset
dataset = datasets.ImageFolder(data_dir, transform=transform)
data_loader = DataLoader(dataset, batch_size=8, shuffle=False)

# Load the trained model
model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
model.classifier[6] = nn.Linear(4096, len(dataset.classes))
model.load_state_dict(torch.load(model_path))
model = model.to(device)
model.eval()

# Evaluate the model
correct, total = 0, 0
with torch.no_grad():
    for images, labels in data_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"Model Accuracy on Test Data: {accuracy:.2f}%")
