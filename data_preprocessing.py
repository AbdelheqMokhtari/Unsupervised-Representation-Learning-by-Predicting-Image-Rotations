import torch
from torchvision import datasets, transforms
import os
import shutil

# ==========================================
# CONFIGURATION
# ==========================================
DATA_ROOT = './data'  # Folder where .pt files will be saved
RAW_DOWNLOAD_DIR = os.path.join(DATA_ROOT, 'MNIST') # Temporary folder for raw download

# Mirror fix for 403 errors
datasets.MNIST.mirrors = [
    'https://ossci-datasets.s3.amazonaws.com/mnist/'
]

def get_mnist_data():
    """
    Downloads MNIST temporarily to load it into memory.
    """
    print(f"--- 1. Downloading Data to {DATA_ROOT} ---")
    
    # Download (This creates data/MNIST/raw/...)
    train_dataset = datasets.MNIST(root=DATA_ROOT, train=True, download=True)
    test_dataset = datasets.MNIST(root=DATA_ROOT, train=False, download=True)
    
    # Load into tensors
    train_X = train_dataset.data.float() / 255.0
    train_Y = train_dataset.targets
    test_X = test_dataset.data.float() / 255.0
    test_Y = test_dataset.targets
            
    return (train_X, train_Y), (test_X, test_Y)

def split_training_data(images, labels, n_per_class=10):
    print(f"--- 2. Splitting Training Data ({n_per_class} per class) ---")
    mini_indices = []
    remainder_indices = []
    class_counts = {i: 0 for i in range(10)}
    
    for idx, label in enumerate(labels):
        l = label.item()
        if class_counts[l] < n_per_class:
            mini_indices.append(idx)
            class_counts[l] += 1
        else:
            remainder_indices.append(idx)

    mini_X = images[mini_indices]
    mini_Y = labels[mini_indices]
    remainder_X = images[remainder_indices]
    
    return (mini_X, mini_Y), remainder_X

def create_rotated_dataset(images, angles=[0, 90, 180, 270]):
    print(f"--- 3. Creating Rotation Task (Angles: {angles}) ---")
    all_X = []
    all_Y = []

    # Ensure channel dim (N, 1, 28, 28)
    if images.ndim == 3:
        images = images.unsqueeze(1)

    for i, angle in enumerate(angles):
        k = angle // 90
        rotated_batch = torch.rot90(images, k, dims=[2, 3])
        labels_batch = torch.full((len(images),), i, dtype=torch.long)
        all_X.append(rotated_batch)
        all_Y.append(labels_batch)

    final_X = torch.cat(all_X, dim=0)
    final_Y = torch.cat(all_Y, dim=0)
    
    perm = torch.randperm(len(final_Y))
    return final_X[perm], final_Y[perm]

def print_distribution(labels, dataset_name):
    unique_classes, counts = torch.unique(labels, return_counts=True)
    print(f"\n>>> {dataset_name} Distribution:")
    for cls, count in zip(unique_classes, counts):
        print(f"   Class {cls.item()}: {count.item()}")

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # A. Get Data
    (train_X_raw, train_Y_raw), (test_X, test_Y) = get_mnist_data()
    
    # Fix Test dims immediately
    if test_X.ndim == 3: test_X = test_X.unsqueeze(1)

    # B. Split
    (mini_X, mini_Y), remainder_X = split_training_data(train_X_raw, train_Y_raw, n_per_class=10)
    if mini_X.ndim == 3: mini_X = mini_X.unsqueeze(1)
        
    # C. Create Rotation Data
    rotation_X, rotation_Y = create_rotated_dataset(remainder_X)
    
    # D. Print Stats
    print_distribution(mini_Y, "Mini Labeled")
    print_distribution(rotation_Y, "Rotation")
    
    # E. Save Datasets
    print("\n--- Saving Datasets to .pt files ---")
    
    # Ensure data folder exists (it should, but just in case)
    os.makedirs(DATA_ROOT, exist_ok=True)
    
    torch.save({'X': mini_X, 'Y': mini_Y}, os.path.join(DATA_ROOT, 'mini_labeled_dataset.pt'))
    print("-> Saved 'data/mini_labeled_dataset.pt'")
    
    torch.save({'X': rotation_X, 'Y': rotation_Y}, os.path.join(DATA_ROOT, 'rotation_dataset.pt'))
    print("-> Saved 'data/rotation_dataset.pt'")
    
    torch.save({'X': test_X, 'Y': test_Y}, os.path.join(DATA_ROOT, 'test_dataset.pt'))
    print("-> Saved 'data/test_dataset.pt'")
    
    # ==========================================
    # F. CLEANUP (DELETE RAW FILES)
    # ==========================================
    print("\n--- Cleaning up Raw Data ---")
    if os.path.exists(RAW_DOWNLOAD_DIR):
        print(f"Deleting raw MNIST folder: {RAW_DOWNLOAD_DIR}")
        shutil.rmtree(RAW_DOWNLOAD_DIR)
        print("-> Raw files deleted successfully.")
    else:
        print("-> Raw folder not found (already clean).")

    print("\n[Done] Your 'data/' folder now contains only the .pt files.")