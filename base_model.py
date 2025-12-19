import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, random_split
import os
import json

# ==========================================
# CONFIGURATION
# ==========================================
MINI_DATA_PATH = 'data/mini_labeled_dataset.pt' 
TEST_DATA_PATH = 'data/test_dataset.pt'         

# Saving Configuration
MODEL_DIR = 'model'                 
LOG_DIR = 'Training/baseline'  # Distinct folder for baseline results      

BEST_MODEL_NAME = 'best_scratch_model.pth'
LOG_FILE_NAME = 'scratch_logs.json'

# Ensure directories exist
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ==========================================
# 1. MODEL DEFINITION (Same VGG-Style)
# ==========================================
class RotationCNN(nn.Module):
    def __init__(self):
        super(RotationCNN, self).__init__()
        
        # --- Block 1: 32 Filters (Simplified) ---
        # Input: (1, 28, 28)
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2) 
        ) # Output: (32, 14, 14)
        
        # --- Block 2: 64 Filters (Simplified) ---
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        ) # Output: (64, 7, 7)
        
        # --- Block 3: 128 Filters (Simplified) ---
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        ) # Output: (128, 3, 3)

        # --- Adaptive Pooling ---
        # Forces output to be (128, 3, 3) so flattening is safe
        self.avgpool = nn.AdaptiveAvgPool2d((3, 3))
        
        # --- Classifier (Significantly Lighter) ---
        self.flatten_dim = 128 * 3 * 3  # = 1152
        
        self.fc_layers = nn.Sequential(
            nn.Linear(self.flatten_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            # Final Layer: 4 Outputs (0, 90, 180, 270)
            # (In Phase 2, you will replace this with: nn.Linear(256, 10))
            nn.Linear(256, 4) 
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
def train_scratch(model, train_loader, val_loader, epochs=100, device='cpu'):
    # Train ALL parameters (no freezing)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0.0
    
    # Early Stopping Config
    best_loss = float('inf')
    patience = 15
    min_delta = 1e-3
    counter = 0
    
    history = {'epoch': [], 'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    print(f"\n--- Starting Training from Scratch on {device} ---")
    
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
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            save_path = os.path.join(MODEL_DIR, BEST_MODEL_NAME)
            torch.save(model.state_dict(), save_path)
            saved_msg = f"-> Saved Best Model"
            
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{epochs}] | "
                  f"Loss: {epoch_train_loss:.4f} | Acc: {epoch_train_acc:.1f}% | "
                  f"Val Acc: {epoch_val_acc:.1f}% {saved_msg}")

        # Early Stopping
        if epoch_val_loss < (best_loss - min_delta):
            best_loss = epoch_val_loss
            counter = 0 
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break

    # Save Logs
    with open(os.path.join(LOG_DIR, LOG_FILE_NAME), 'w') as f:
        json.dump(history, f, indent=4)
        
    print(f"Training Complete. Best Validation Accuracy: {best_val_acc:.2f}%")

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
    
    # Batch size can be small for small data
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    
    # --- 2. Initialize Model (Random Weights) ---
    model = RotationCNN().to(device)
    
    # IMPORTANT: Change output to 10 classes immediately
    # We are NOT loading weights, so we just overwrite the layer with random init
    print("Initializing Output Layer for 10 classes (Random Weights)...")
    model.fc_layers[3] = nn.Linear(256, 10).to(device)
    
    # --- 3. Train ---
    # We train for more epochs (100) because training from scratch takes longer to converge
    train_scratch(model, train_loader, val_loader, epochs=100, device=device)
    
    # --- 4. Final Evaluation ---
    print("\n--- Final Evaluation on Full Test Set (10k images) ---")
    
    # Load Best Model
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
            
    print("="*40)
    print(f"BASELINE ACCURACY (From Scratch): {100 * correct / total:.2f}%")
    print("="*40)