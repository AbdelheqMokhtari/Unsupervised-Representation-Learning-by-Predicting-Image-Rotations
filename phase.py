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
# Paths
PRETRAINED_MODEL_PATH = 'model/best_rotation_model.pth'
MINI_DATA_PATH = 'data/mini_labeled_dataset.pt' 
TEST_DATA_PATH = 'data/test_dataset.pt'         

# Saving Configuration
MODEL_DIR = 'model'                 # <--- Model goes here
LOG_DIR = 'Training/phase_2'        # <--- Logs go here

BEST_MODEL_NAME = 'best_transfer_model.pth'
LOG_FILE_NAME = 'transfer_logs.json'

# Ensure directories exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ==========================================
# 1. MODEL DEFINITION
# ==========================================
class RotationCNN(nn.Module):
    def __init__(self):
        super(RotationCNN, self).__init__()
        # --- Feature Extractor ---
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        self.flatten_dim = 128 * 3 * 3
        
        # --- Classifier ---
        self.fc1 = nn.Linear(self.flatten_dim, 256)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 4) 

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.view(-1, self.flatten_dim)
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = self.fc2(x)
        return x

# ==========================================
# 2. TRAINING UTILS
# ==========================================
def train_transfer(model, train_loader, val_loader, epochs=50, device='cpu'):
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), 
                           lr=0.001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0.0
    best_loss = float('inf')
    patience = 10 
    counter = 0
    
    history = {'epoch': [], 'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    print(f"\n--- Starting Transfer Learning on {device} ---")
    
    for epoch in range(epochs):
        # --- TRAIN ---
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
            
        # --- VALIDATION ---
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

        # Metrics
        epoch_train_loss = running_loss / len(train_loader)
        epoch_train_acc = 100 * correct_train / total_train
        
        if len(val_loader) > 0:
            epoch_val_loss = val_loss / len(val_loader)
            epoch_val_acc = 100 * correct_val / total_val
        else:
            epoch_val_loss = 0
            epoch_val_acc = 0

        # Log
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        
        saved_msg = ""
        # --- SAVE BEST MODEL TO 'model/' FOLDER ---
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            save_path = os.path.join(MODEL_DIR, BEST_MODEL_NAME)
            torch.save(model.state_dict(), save_path)
            saved_msg = f"-> Saved Best Model to {save_path}"
            
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{epochs}] | "
                  f"Loss: {epoch_train_loss:.4f} | Acc: {epoch_train_acc:.1f}% | "
                  f"Val Acc: {epoch_val_acc:.1f}% {saved_msg}")

        # Early Stopping
        if epoch_val_loss < best_loss:
            best_loss = epoch_val_loss
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break

    # --- SAVE LOGS TO 'Training/phase_2/' FOLDER ---
    log_path = os.path.join(LOG_DIR, LOG_FILE_NAME)
    with open(log_path, 'w') as f:
        json.dump(history, f, indent=4)
        
    print(f"Training Complete. Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Logs saved to: {log_path}")

# ==========================================
# 3. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- 1. Load Data ---
    if not os.path.exists(MINI_DATA_PATH):
        print(f"Error: {MINI_DATA_PATH} not found.")
        exit()
        
    print(f"Loading Mini Dataset from {MINI_DATA_PATH}...")
    mini_data = torch.load(MINI_DATA_PATH)
    X_mini, Y_mini = mini_data['X'], mini_data['Y'] 

    if X_mini.ndim == 3: 
        print("-> Adding missing channel dimension...")
        X_mini = X_mini.unsqueeze(1) 
    
    # Split Mini-Set (80 Train / 20 Val)
    dataset = TensorDataset(X_mini, Y_mini)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    
    # --- 2. Load Model & Freeze ---
    model = RotationCNN().to(device)
    
    # A. Load Pre-trained Weights
    if os.path.exists(PRETRAINED_MODEL_PATH):
        print(f"Loading weights from {PRETRAINED_MODEL_PATH}...")
        model.load_state_dict(torch.load(PRETRAINED_MODEL_PATH, map_location=device))
    else:
        print("Error: Pre-trained model not found!")
        exit()

    # B. Freeze Layers
    print("Freezing Convolutional layers...")
    for param in model.parameters():
        param.requires_grad = False
        
    # C. Unfreeze FC1
    print("Unfreezing FC1...")
    for param in model.fc1.parameters():
        param.requires_grad = True
        
    # D. Replace FC2
    print("Replacing Output Layer (4 -> 10 classes)...")
    model.fc2 = nn.Linear(256, 10).to(device)
    
    # --- 3. Train ---
    train_transfer(model, train_loader, val_loader, epochs=100, device=device)
    
    # --- 4. Final Evaluation ---
    print("\n--- Final Evaluation on Full Test Set (10k images) ---")
    
    # Load the best model from the 'model/' directory
    best_model_path = os.path.join(MODEL_DIR, BEST_MODEL_NAME)
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()
    
    # Load Test Data
    test_data = torch.load(TEST_DATA_PATH)
    X_test, Y_test = test_data['X'], test_data['Y']
    
    if X_test.ndim == 3:
        print("-> Adding missing channel dimension to Test Set...")
        X_test = X_test.unsqueeze(1)
        
    test_loader = DataLoader(TensorDataset(X_test, Y_test), batch_size=1000, shuffle=False)
    
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    print(f"Final Accuracy on MNIST Test Set: {100 * correct / total:.2f}%")