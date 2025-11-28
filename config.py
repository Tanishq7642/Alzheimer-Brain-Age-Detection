import torch
import os
from pathlib import Path

class Config:
    BASE_DIR = Path(__file__).resolve().parent
    DATA_DIR = BASE_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"

    MODEL_DIR = BASE_DIR / "models"         # <-- ADD THIS
    LOG_DIR = BASE_DIR / "logs"
    RESULTS_DIR = BASE_DIR / "results"

    KAGGLE_DATASET = "ninadaithal/oasis-1-shinohara"
    
    INPUT_SIZE = (128, 128, 128)
    
    # Model Parameters
    MODEL_NAME = '3D_ResNet18_BrainAge'
    INPUT_SIZE = (160, 192, 160)
    BATCH_SIZE = 4
    NUM_EPOCHS = 10
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-5
    
    # Training
    EARLY_STOPPING_PATIENCE = 15
    REDUCE_LR_PATIENCE = 7
    REDUCE_LR_FACTOR = 0.5
    MIN_LR = 1e-7
    
    # Data Split
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 4 if torch.cuda.is_available() else 0
    
    # Random Seed
    SEED = 42
    
    # Age Range (for filtering outliers)
    MIN_AGE = 18
    MAX_AGE = 100
    
    @staticmethod
    def create_directories():
        """Create necessary directories"""
        dirs = [
            Config.DATA_DIR,
            Config.RAW_DATA_DIR,
            Config.PROCESSED_DATA_DIR,
            Config.MODEL_DIR,
            Config.RESULTS_DIR,
            Config.LOG_DIR,   # <- changed from LOGS_DIR to LOG_DIR
        ]
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
        print("✓ All directories created successfully")
