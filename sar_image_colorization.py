import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import os
from matplotlib import pyplot as plt

# --- Define UNet Model for Colorization ---
class UNetColor(nn.Module):
    def __init__(self):
        super(UNetColor, self).__init__()
        # Encoder
        self.enc1 = nn.Conv2d(1, 64, 3, padding=1)
        self.enc2 = nn.Conv2d(64, 128, 3, padding=1)
        self.enc3 = nn.Conv2d(128, 256, 3, padding=1)
        self.enc4 = nn.Conv2d(256, 512, 3, padding=1)
        # Decoder
        self.dec4 = nn.Conv2d(512, 256, 3, padding=1)
        self.dec3 = nn.Conv2d(256, 128, 3, padding=1)
        self.dec2 = nn.Conv2d(128, 64, 3, padding=1)
        self.dec1 = nn.Conv2d(64, 3, 3, padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, x):
        e1 = F.relu(self.enc1(x))
        e2 = F.relu(self.enc2(self.pool(e1)))
        e3 = F.relu(self.enc3(self.pool(e2)))
        e4 = F.relu(self.enc4(self.pool(e3)))
        
        d4 = F.relu(self.dec4(self.up(e4)))
        d3 = F.relu(self.dec3(self.up(d4)))
        d2 = F.relu(self.dec2(self.up(d3)))
        d1 = torch.sigmoid(self.dec1(self.up(d2)))
        return d1

# --- Dataset Class for SAR Images ---
class SARDataset(Dataset):
    def __init__(self, sar_folder, rgb_folder):
        self.sar_images = sorted([os.path.join(sar_folder, f) for f in os.listdir(sar_folder)])
        self.rgb_images = sorted([os.path.join(rgb_folder, f) for f in os.listdir(rgb_folder)])
        
    def __len__(self):
        return len(self.sar_images)
    
    def __getitem__(self, idx):
        sar = cv2.imread(self.sar_images[idx], cv2.IMREAD_GRAYSCALE)
        sar = cv2.resize(sar, (256, 256)) / 255.0
        sar = np.expand_dims(sar, axis=0)
        
        rgb = cv2.imread(self.rgb_images[idx])
        rgb = cv2.resize(rgb, (256, 256)) / 255.0
        rgb = rgb.transpose((2,0,1))
        
        return torch.FloatTensor(sar), torch.FloatTensor(rgb)

# --- Training Setup ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNetColor().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

# --- Load Dataset ---
train_dataset = SARDataset("SAR_images_folder", "RGB_images_folder")
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

# --- Training Loop ---
epochs = 20
for epoch in range(epochs):
    for sar, rgb in train_loader:
        sar, rgb = sar.to(device), rgb.to(device)
        optimizer.zero_grad()
        output = model(sar)
        loss = criterion(output, rgb)
        loss.backward()
        optimizer.step()
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

# --- Colorize a Test Image ---
def colorize_sar_image(model, img_path):
    model.eval()
    sar = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    sar_resized = cv2.resize(sar, (256,256)) / 255.0
    sar_tensor = torch.FloatTensor(sar_resized).unsqueeze(0).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(sar_tensor).cpu().squeeze(0).numpy()
    
    output = np.transpose(output, (1,2,0))
    output = (output * 255).astype(np.uint8)
    
    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1)
    plt.title("Grayscale SAR")
    plt.imshow(sar, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1,2,2)
    plt.title("Colorized SAR")
    plt.imshow(output)
    plt.axis('off')
    plt.show()

# Example
colorize_sar_image(model, "SAR_test_image.jpg")
