import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import nibabel as nib
import os
from dataset import create_data_loaders
from evaluate import Evaluator



from config import Config
from model import get_model


class GradCAM3D:
    """Gradient-weighted Class Activation Mapping for 3D CNNs"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, target_age=None):
        """Generate Grad-CAM heatmap"""
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Backward pass
        self.model.zero_grad()
        output.backward()
        
        # Compute weights
        weights = torch.mean(self.gradients, dim=(2, 3, 4), keepdim=True)
        
        # Compute weighted combination
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)  # ReLU to keep only positive influences
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.squeeze().cpu().numpy()
    
    def visualize_cam(self, mri_scan, cam, save_path, slice_idx=None):
        """Visualize Grad-CAM overlay on MRI scan"""
        # If slice_idx not provided, use middle slice
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        depth = cam.shape[2]
        slice_idx = depth // 2
        cam_slice = cam[:, :, slice_idx]
        mri_depth = mri_scan.shape[2]
        mri_slice_idx = min(slice_idx, mri_depth - 1)
        mri_slice = mri_scan[:, :, mri_slice_idx]
        # Resize CAM to match MRI dimensions
        from scipy.ndimage import zoom
        zoom_factors = [s1 / s2 for s1, s2 in zip(mri_slice.shape, cam_slice.shape)]
        cam_resized = zoom(cam_slice, zoom_factors, order=1)
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Original MRI
        axes[0].imshow(mri_slice.T, cmap='gray', origin='lower')
        axes[0].set_title('Original MRI', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Grad-CAM heatmap
        axes[1].imshow(cam_resized.T, cmap='jet', origin='lower')
        axes[1].set_title('Grad-CAM Heatmap', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(mri_slice.T, cmap='gray', origin='lower')
        axes[2].imshow(cam_resized.T, cmap='jet', alpha=0.5, origin='lower')
        axes[2].set_title('Overlay', fontsize=14, fontweight='bold')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()


def generate_gradcam_visualizations(model, test_loader, num_samples=5):
    """Generate Grad-CAM for sample predictions"""
    print("\n" + "="*60)
    print("GENERATING GRAD-CAM VISUALIZATIONS")
    print("="*60 + "\n")
    
    # Get target layer (last conv layer)
    target_layer = model.layer4[-1].conv2
    
    # Initialize Grad-CAM
    gradcam = GradCAM3D(model, target_layer)
    
    # Generate visualizations
    model.eval()
    count = 0
    
    for batch_idx, (data, ages) in enumerate(test_loader):
        if count >= num_samples:
            break
        
        for i in range(data.size(0)):
            if count >= num_samples:
                break
            
            # Get single sample
            input_tensor = data[i:i+1].to(Config.DEVICE)
            input_tensor.requires_grad = True
            
            # Generate CAM
            cam = gradcam.generate_cam(input_tensor)
            
            # Get MRI scan
            mri_scan = data[i, 0].cpu().numpy()
            
            # Save visualization
            save_path = os.path.join(
                Config.RESULTS_DIR,
                f'gradcam_sample_{count+1}.png'
            )
            gradcam.visualize_cam(mri_scan, cam, save_path)
            
            print(f"✓ Generated Grad-CAM {count+1}/{num_samples}")
            count += 1
    
    print(f"\n✓ Grad-CAM visualizations saved to: {Config.RESULTS_DIR}")


def main():
    """Main evaluation function"""
    Config.create_directories()
    
    # Load data
    print("Loading data...")
    _, _, test_loader, test_df = create_data_loaders()
    
    # Load best model
    model = get_model()
    checkpoint_path = os.path.join(Config.MODEL_DIR, 'best_model.pth')
    
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=Config.DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Loaded best model from epoch {checkpoint['epoch']}")
    else:
        print("❌ No trained model found. Please run train.py first.")
        return
    
    # Evaluate model
    evaluator = Evaluator(model, test_loader, test_df, Config.DEVICE)
    results_df = evaluator.evaluate()
    
    # Generate Grad-CAM visualizations
    generate_gradcam_visualizations(model, test_loader, num_samples=5)
    
    print("\n✓ Evaluation complete!")


if __name__ == "__main__":
    main()