# inference.py
import torch
import numpy as np
from model import get_model
from preprocessing import MRIPreprocessor
from config import Config

def predict_brain_age(mri_path, chronological_age=None):
    """
    Predict brain age and compute Brain Age Gap
    
    Args:
        mri_path: Path to MRI scan (.nii or .nii.gz)
        chronological_age: Actual age (optional, for BAG computation)
    
    Returns:
        dict with predicted_age and brain_age_gap
    """
    # Load model
    model = get_model()
    checkpoint_path = Config.MODEL_DIR + '/best_model.pth'
    checkpoint = torch.load(checkpoint_path, map_location=Config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Preprocess MRI
    print(f"Preprocessing {mri_path}...")
    preprocessor = MRIPreprocessor()
    mri_data = preprocessor.preprocess_single_mri(mri_path)
    
    if mri_data is None:
        return None
    
    # Prepare tensor
    mri_tensor = torch.from_numpy(mri_data).unsqueeze(0).unsqueeze(0).float()
    mri_tensor = mri_tensor.to(Config.DEVICE)
    
    # Predict
    with torch.no_grad():
        predicted_age = model(mri_tensor).item()
    
    # Compute Brain Age Gap
    bag = None
    if chronological_age is not None:
        bag = predicted_age - chronological_age
    
    result = {
        'predicted_age': predicted_age,
        'chronological_age': chronological_age,
        'brain_age_gap': bag
    }
    
    return result

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python inference.py <mri_path> [chronological_age]")
        sys.exit(1)
    
    mri_path = sys.argv[1]
    chronological_age = float(sys.argv[2]) if len(sys.argv) > 2 else None
    
    result = predict_brain_age(mri_path, chronological_age)
    
    if result:
        print(f"\nResults:")
        print(f"  Predicted Brain Age: {result['predicted_age']:.1f} years")
        if result['brain_age_gap'] is not None:
            print(f"  Chronological Age: {result['chronological_age']:.1f} years")
            print(f"  Brain Age Gap: {result['brain_age_gap']:+.1f} years")
            
            if result['brain_age_gap'] > 5:
                print("  ⚠ Significant accelerated aging detected")
            elif result['brain_age_gap'] < -5:
                print("  ✓ Brain appears younger than chronological age")
    else:
        print("❌ Prediction failed")