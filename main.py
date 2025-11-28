import sys
import argparse
from config import Config

def setup_environment():
    """Setup project environment"""
    print("Setting up project environment...")
    Config.create_directories()
    print("✓ Directories created")

def download_data():
    """Download dataset from Kaggle"""
    print("\n" + "="*60)
    print("STEP 1: DOWNLOADING DATASET")
    print("="*60)
    from download_dataset import download_alzheimer_dataset
    success = download_alzheimer_dataset()
    if not success:
        print("❌ Dataset download failed. Please check Kaggle credentials.")
        sys.exit(1)

def preprocess_data():
    """Preprocess MRI scans"""
    print("\n" + "="*60)
    print("STEP 2: PREPROCESSING MRI SCANS")
    print("="*60)
    from preprocessing import prepare_metadata, MRIPreprocessor
    
    metadata = prepare_metadata()
    if metadata is None:
        print("❌ Failed to prepare metadata")
        sys.exit(1)
    
    preprocessor = MRIPreprocessor()
    processed_df = preprocessor.process_dataset(metadata)
    print("✓ Preprocessing complete")

def train_model():
    """Train brain age prediction model"""
    print("\n" + "="*60)
    print("STEP 3: TRAINING MODEL")
    print("="*60)
    from train import main as train_main
    train_main()

def evaluate_model():
    """Evaluate model and compute Brain Age Gap"""
    print("\n" + "="*60)
    print("STEP 4: EVALUATING MODEL & COMPUTING BAG")
    print("="*60)
    from evaluate import main as eval_main
    eval_main()

def main():
    parser = argparse.ArgumentParser(
        description='Alzheimer\'s Brain Age Gap Prediction Pipeline'
    )
    parser.add_argument(
        '--step',
        type=str,
        choices=['all', 'download', 'preprocess', 'train', 'evaluate'],
        default='all',
        help='Which step to run (default: all)'
    )
    parser.add_argument(
        '--skip-download',
        action='store_true',
        help='Skip dataset download if already downloaded'
    )
    
    args = parser.parse_args()
    
    # Setup
    setup_environment()
    
    print("\n" + "="*70)
    print(" "*10 + "ALZHEIMER'S BRAIN AGE GAP PREDICTION PROJECT")
    print(" "*20 + "Complete Pipeline Execution")
    print("="*70 + "\n")
    
    try:
        if args.step == 'all':
            # Complete pipeline
            if not args.skip_download:
                download_data()
            preprocess_data()
            train_model()
            evaluate_model()
            
        elif args.step == 'download':
            download_data()
            
        elif args.step == 'preprocess':
            preprocess_data()
            
        elif args.step == 'train':
            train_model()
            
        elif args.step == 'evaluate':
            evaluate_model()
        
        print("\n" + "="*70)
        print(" "*25 + "✓ PIPELINE COMPLETE!")
        print("="*70)
        print(f"\nResults saved in: {Config.RESULTS_DIR}")
        print(f"Models saved in: {Config.MODEL_DIR}")
        print("\nNext steps:")
        print("  - Check results/ folder for plots and analysis")
        print("  - Review evaluation_results.csv for detailed predictions")
        print("  - Examine Grad-CAM visualizations for model interpretability")
        
    except KeyboardInterrupt:
        print("\n\n❌ Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Pipeline failed with error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()