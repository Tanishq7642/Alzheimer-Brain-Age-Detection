import os
import zipfile
from kaggle.api.kaggle_api_extended import KaggleApi
from config import Config

def setup_kaggle_api():
    r"""
    Setup Kaggle API credentials
    Prerequisites:
    1. Create a Kaggle account
    2. Go to Account settings -> Create New API Token
    3. Download kaggle.json
    4. Place it in ~/.kaggle/ (Linux/Mac) or C:\Users\<username>\.kaggle\ (Windows)
    """
    kaggle_dir = os.path.expanduser('~/.kaggle')
    kaggle_json = os.path.join(kaggle_dir, 'kaggle.json')
    
    if not os.path.exists(kaggle_json):
        print("⚠ Kaggle API credentials not found!")
        print("\nPlease follow these steps:")
        print("1. Go to https://www.kaggle.com/")
        print("2. Login and go to Account -> Create New API Token")
        print("3. Download kaggle.json")
        print(f"4. Place it in: {kaggle_dir}")
        return False
    
    # Set proper permissions (Unix-like systems)
    if os.name != 'nt':
        os.chmod(kaggle_json, 0o600)
    
    return True

def download_alzheimer_dataset():
    """Download OASIS Alzheimer's dataset from Kaggle"""
    
    print("=" * 60)
    print("ALZHEIMER'S DATASET DOWNLOAD")
    print("=" * 60)
    
    # Setup directories
    Config.create_directories()
    
    # Check Kaggle credentials
    if not setup_kaggle_api():
        return False
    
    # Initialize Kaggle API
    api = KaggleApi()
    api.authenticate()
    
    print(f"\n📥 Downloading dataset: {Config.KAGGLE_DATASET}")
    print(f"📁 Destination: {Config.RAW_DATA_DIR}")
    
    try:
        # Download dataset
        api.dataset_download_files(
            Config.KAGGLE_DATASET,
            path=Config.RAW_DATA_DIR,
            unzip=True
        )
        
        print("✓ Dataset downloaded successfully!")
        
                # List downloaded files
        print("\n📂 Downloaded files:")
        base_dir = str(Config.RAW_DATA_DIR)

        for root, dirs, files in os.walk(base_dir):
            # Compute indentation level relative to base_dir
            rel_path = os.path.relpath(root, base_dir)
            level = 0 if rel_path == "." else rel_path.count(os.sep)

            indent = " " * 2 * level
            print(f"{indent}{os.path.basename(root)}/")

            subindent = " " * 2 * (level + 1)
            for file in files[:5]:  # Show first 5 files
                print(f"{subindent}{file}")
            if len(files) > 5:
                print(f"{subindent}... and {len(files) - 5} more files")

        
        return True
        
    except Exception as e:
        print(f"❌ Error downloading dataset: {str(e)}")
        return False

if __name__ == "__main__":
    success = download_alzheimer_dataset()
    if success:
        print("\n✓ Ready to proceed with preprocessing!")
    else:
        print("\n❌ Please fix the issues and try again.")