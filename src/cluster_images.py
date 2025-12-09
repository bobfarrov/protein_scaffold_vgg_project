import os
import shutil
import torch
import numpy as np
from torchvision import models, transforms
from PIL import Image
from sklearn.cluster import KMeans

# Paths
input_dir = "images"  # Path to your images folder
output_dir = "images_clustered"  # Folder to save clustered images
os.makedirs(output_dir, exist_ok=True)

# Load pre-trained VGG16 model for feature extraction
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vgg16 = models.vgg16(pretrained=True).features.to(device).eval()

# Image transformations (VGG input requirements)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Function to extract features
def extract_features(img_path):
    image = Image.open(img_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = vgg16(image).cpu().numpy().flatten()
    return features

# Extract features from all images
print("Extracting features from images...")
image_files = [f for f in os.listdir(input_dir) if f.endswith(".png")]
features = []
image_paths = []

for img_file in image_files:
    img_path = os.path.join(input_dir, img_file)
    feature = extract_features(img_path)
    features.append(feature)
    image_paths.append(img_path)

features = np.array(features)

# Cluster images using K-Means
n_clusters = 3  # Set the number of clusters
print(f"Clustering images into {n_clusters} groups...")
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
labels = kmeans.fit_predict(features)

# Organize images into cluster folders
for label, img_path in zip(labels, image_paths):
    cluster_folder = os.path.join(output_dir, f"cluster_{label}")
    os.makedirs(cluster_folder, exist_ok=True)
    shutil.copy(img_path, os.path.join(cluster_folder, os.path.basename(img_path)))

print(f"Images clustered into {n_clusters} groups. Results saved in '{output_dir}'.")
