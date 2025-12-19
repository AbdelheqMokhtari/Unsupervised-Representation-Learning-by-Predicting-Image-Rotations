import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, random_split
import time
import os
import json

# ==========================================
# CONFIGURATION
# ==========================================
MODEL_SAVE_DIR = 'model'
LOG_DIR = 'Training/phase_1'
BEST_MODEL_NAME = 'best_rotation_model.pth'
LOG_FILE_NAME = 'training_logs.json'
DATA_PATH = 'data/rotation_dataset.pt'

# Ensure directories exist
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ==========================================
# 1. MODEL DEFINITION
# ==========================================
class RotationCNN(nn.Module):
    def __init__(self):
        super(RotationCNN, self).__init__()
        
        # --- Block 1: 64 Filters ---
        # Input: (1, 28, 28)
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2) 
        ) # Output: (64, 14, 14)
        
        # --- Block 2: 128 Filters ---
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        ) # Output: (128, 7, 7)
        
        # --- Block 3: 256 Filters (Simplified VGG) ---
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        ) # Output: (256, 3, 3)

        # --- Adaptive Pooling ---
        # Ensures output is always (256, 3, 3) regardless of input variations
        self.avgpool = nn.AdaptiveAvgPool2d((3, 3))
        
        # --- Classifier ---
        self.flatten_dim = 256 * 3 * 3
        
        self.fc_layers = nn.Sequential(
            nn.Linear(self.flatten_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            # Final Layer: 4 Outputs (0, 90, 180, 270)
            # Note: For Phase 2, you will replace this specific layer
            nn.Linear(512, 4) 
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc_layers(x)
        return x

# ==========================================
# 2. TRAINING UTILS
# ==========================================
def train_model(model, train_loader, val_loader, epochs=10, device='cpu'):
    criterion = nn.CrossEntropyLoss()
    # Weight Decay (L2 Regularization) helps prevent overfitting
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    best_val_acc = 0.0
    
    # Structure for JSON logs
    history = {
        'epoch': [],
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    # Early Stopping Variables
    patience = 5
    counter = 0
    best_loss = float('inf')

    print(f"\n--- Starting Training on {device} ---")
    
    for epoch in range(epochs):
        start_time = time.time()
        
        # --- TRAINING PHASE ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        # --- VALIDATION PHASE ---
        model.eval()
        correct_val = 0
        total_val = 0
        val_loss = 0.0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        # --- METRICS & LOGGING ---
        epoch_train_loss = running_loss / len(train_loader)
        epoch_train_acc = 100 * correct_train / total_train
        epoch_val_acc = 100 * correct_val / total_val
        epoch_val_loss = val_loss / len(val_loader)
        
        # Update History Dictionary
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        
        saved_msg = ""
        
        # Save Best Model based on Accuracy
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            save_path = os.path.join(MODEL_SAVE_DIR, BEST_MODEL_NAME)
            torch.save(model.state_dict(), save_path)
            saved_msg = "-> Saved Best Model"
        
        print(f"Epoch [{epoch+1}/{epochs}] | "
              f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.2f}% "
              f"{saved_msg}")

        # Early Stopping Logic (Optional but good for avoiding overfitting)
        if epoch_val_loss < best_loss:
            best_loss = epoch_val_loss
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break

    # --- SAVE LOGS TO JSON ---
    log_path = os.path.join(LOG_DIR, LOG_FILE_NAME)
    with open(log_path, 'w') as f:
        json.dump(history, f, indent=4)
        
    print(f"\n--- Training Complete. Best Val Acc: {best_val_acc:.2f}% ---")
    print(f"Logs saved to: {log_path}")
    print(f"Model saved to: {os.path.join(MODEL_SAVE_DIR, BEST_MODEL_NAME)}")

# ==========================================
# 3. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # Check device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. LOAD DATA FROM FILE
    if not os.path.exists(DATA_PATH):
        print(f"Error: '{DATA_PATH}' not found! Run the preprocessing script first.")
        exit()
        
    print(f"Loading data from {DATA_PATH}...")
    data = torch.load(DATA_PATH)
    X = data['X'] # Expecting Shape (N, 1, 28, 28)
    Y = data['Y']
    print(f"Loaded Rotation Dataset: {X.shape}")
    
    # 2. Create Dataset & Split
    full_dataset = TensorDataset(X, Y)
    
    # Use 80% for training, 20% for validation
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])
    
    print(f"Train samples: {len(train_ds)} | Validation samples: {len(val_ds)}")
    
    # 3. Create DataLoaders
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    
    # 4. Initialize Model
    model = RotationCNN().to(device)
    
    # 5. Train
    train_model(model, train_loader, val_loader, epochs=20, device=device)