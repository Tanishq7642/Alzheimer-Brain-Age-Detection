import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from config import Config
import random

class BrainAgeDataset(Dataset):
    """PyTorch Dataset for Brain Age Prediction"""
    
    def __init__(self, metadata_df, augment=False):
        """
        Args:
            metadata_df: DataFrame with 'processed_path' and 'age' columns
            augment: Whether to apply data augmentation
        """
        self.metadata = metadata_df.reset_index(drop=True)
        self.augment = augment
        
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        # Load preprocessed MRI scan
        scan_path = self.metadata.iloc[idx]['processed_path']
        mri_scan = np.load(scan_path)
        
        # Get age label
        age = self.metadata.iloc[idx]['age']
        
        # Data augmentation (only during training)
        if self.augment:
            mri_scan = self.augment_scan(mri_scan)
        
        # Add channel dimension and convert to tensor
        mri_scan = torch.from_numpy(mri_scan).unsqueeze(0).float()
        age = torch.tensor(age, dtype=torch.float32)
        
        return mri_scan, age
    
    def augment_scan(self, scan):
        """Apply random augmentations"""
        # Random rotation (small angles)
        if random.random() > 0.5:
            angle = random.uniform(-10, 10)
            scan = self.rotate_3d(scan, angle)
        
        # Random noise
        if random.random() > 0.5:
            noise = np.random.normal(0, 0.01, scan.shape)
            scan = scan + noise
        
        # Random flip
        if random.random() > 0.5:
            axis = random.choice([0, 1, 2])
            scan = np.flip(scan, axis=axis).copy()
        
        return scan
    
    def rotate_3d(self, volume, angle):
        """Rotate 3D volume by small angle"""
        from scipy.ndimage import rotate
        # Rotate along one random axis
        axis = random.choice([(1, 2), (0, 2), (0, 1)])
        return rotate(volume, angle, axes=axis, reshape=False, order=1)


def create_data_loaders():
    """Create train, validation, and test data loaders"""
    
    # Load processed metadata
    metadata_path = Config.PROCESSED_DATA_DIR / 'metadata.csv'

    metadata = pd.read_csv(metadata_path)
    
    # Filter by age range
    metadata = metadata[
        (metadata['age'] >= Config.MIN_AGE) & 
        (metadata['age'] <= Config.MAX_AGE)
    ]
    
    # Shuffle
    metadata = metadata.sample(frac=1, random_state=Config.SEED).reset_index(drop=True)
    
    # Split dataset
    n_samples = len(metadata)
    train_end = int(n_samples * Config.TRAIN_SPLIT)
    val_end = train_end + int(n_samples * Config.VAL_SPLIT)
    
    train_df = metadata[:train_end]
    val_df = metadata[train_end:val_end]
    test_df = metadata[val_end:]
    
    print(f"Dataset splits: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    
    # Create datasets
    train_dataset = BrainAgeDataset(train_df, augment=True)
    val_dataset = BrainAgeDataset(val_df, augment=False)
    test_dataset = BrainAgeDataset(test_df, augment=False)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader, test_loader, test_df