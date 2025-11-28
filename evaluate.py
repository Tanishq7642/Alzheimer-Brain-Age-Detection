import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats
import os

from config import Config
from dataset import create_data_loaders
from model import get_model


class BiasCorrector:
    """Correct age prediction bias using linear regression"""
    
    def __init__(self):
        self.slope = None
        self.intercept = None
    
    def fit(self, predicted_ages, true_ages):
        """Fit linear model: true_age = slope * predicted_age + intercept"""
        self.slope, self.intercept = np.polyfit(predicted_ages, true_ages, 1)
        print(f"Bias correction: y = {self.slope:.4f}x + {self.intercept:.4f}")
    
    def correct(self, predicted_ages):
        """Apply bias correction"""
        if self.slope is None:
            return predicted_ages
        return self.slope * predicted_ages + self.intercept


class Evaluator:
    """Model evaluation and Brain Age Gap analysis"""
    
    def __init__(self, model, test_loader, test_df, device):
        self.model = model
        self.test_loader = test_loader
        self.test_df = test_df
        self.device = device
        self.bias_corrector = BiasCorrector()
    
    def predict(self):
        """Generate predictions for test set"""
        self.model.eval()
        predictions = []
        true_ages = []
        
        print("Generating predictions...")
        with torch.no_grad():
            for data, target in self.test_loader:
                data = data.to(self.device)
                output = self.model(data).squeeze()
                predictions.extend(output.cpu().numpy())
                true_ages.extend(target.numpy())
        
        return np.array(predictions), np.array(true_ages)
    
    def compute_metrics(self, predictions, true_ages):
        """Compute evaluation metrics"""
        mae = mean_absolute_error(true_ages, predictions)
        rmse = np.sqrt(mean_squared_error(true_ages, predictions))
        r2 = r2_score(true_ages, predictions)
        correlation = stats.pearsonr(predictions, true_ages)[0]
        
        metrics = {
            'MAE': mae,
            'RMSE': rmse,
            'R²': r2,
            'Correlation': correlation
        }
        
        return metrics
    
    def compute_brain_age_gap(self, predicted_ages, true_ages):
        """Compute Brain Age Gap (BAG)"""
        bag = predicted_ages - true_ages
        return bag
    
    def plot_predictions(self, predictions, true_ages, corrected_predictions=None):
        """Plot predicted vs actual age"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Raw predictions
        axes[0].scatter(true_ages, predictions, alpha=0.6, s=50)
        axes[0].plot([true_ages.min(), true_ages.max()], 
                     [true_ages.min(), true_ages.max()], 
                     'r--', lw=2, label='Perfect Prediction')
        
        # Add regression line
        z = np.polyfit(true_ages, predictions, 1)
        p = np.poly1d(z)
        axes[0].plot(true_ages, p(true_ages), 'b-', alpha=0.8, label='Regression Line')
        
        axes[0].set_xlabel('Chronological Age (years)', fontsize=12)
        axes[0].set_ylabel('Predicted Age (years)', fontsize=12)
        axes[0].set_title('Raw Predictions', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Corrected predictions
        if corrected_predictions is not None:
            axes[1].scatter(true_ages, corrected_predictions, alpha=0.6, s=50, color='green')
            axes[1].plot([true_ages.min(), true_ages.max()], 
                        [true_ages.min(), true_ages.max()], 
                        'r--', lw=2, label='Perfect Prediction')
            
            axes[1].set_xlabel('Chronological Age (years)', fontsize=12)
            axes[1].set_ylabel('Corrected Predicted Age (years)', fontsize=12)
            axes[1].set_title('Bias-Corrected Predictions', fontsize=14, fontweight='bold')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(Config.RESULTS_DIR, 'age_predictions.png'), dpi=300)
        plt.close()
        print("✓ Prediction plot saved")
    
    def plot_bag_distribution(self, bag_values, diagnoses=None):
        """Plot Brain Age Gap distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Overall BAG distribution
        axes[0].hist(bag_values, bins=30, edgecolor='black', alpha=0.7)
        axes[0].axvline(0, color='red', linestyle='--', lw=2, label='Zero BAG')
        axes[0].axvline(bag_values.mean(), color='blue', linestyle='--', lw=2, 
                       label=f'Mean BAG: {bag_values.mean():.2f} years')
        axes[0].set_xlabel('Brain Age Gap (years)', fontsize=12)
        axes[0].set_ylabel('Frequency', fontsize=12)
        axes[0].set_title('Brain Age Gap Distribution', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # BAG by diagnosis (if available)
        if diagnoses is not None:
            diagnosis_groups = pd.DataFrame({
                'BAG': bag_values,
                'Diagnosis': diagnoses
            })
            
            sns.boxplot(data=diagnosis_groups, x='Diagnosis', y='BAG', ax=axes[1])
            axes[1].axhline(0, color='red', linestyle='--', lw=2)
            axes[1].set_xlabel('Diagnosis', fontsize=12)
            axes[1].set_ylabel('Brain Age Gap (years)', fontsize=12)
            axes[1].set_title('BAG by Clinical Group', fontsize=14, fontweight='bold')
            axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(os.path.join(Config.RESULTS_DIR, 'bag_distribution.png'), dpi=300)
        plt.close()
        print("✓ BAG distribution plot saved")
    
    def statistical_analysis(self, bag_values, diagnoses):
        """Perform statistical tests on BAG across groups"""
        if diagnoses is None:
            return
        
        print("\n" + "="*60)
        print("STATISTICAL ANALYSIS - Brain Age Gap by Diagnosis")
        print("="*60 + "\n")
        
        diagnosis_groups = pd.DataFrame({
            'BAG': bag_values,
            'Diagnosis': diagnoses
        })
        
        # Group statistics
        group_stats = diagnosis_groups.groupby('Diagnosis')['BAG'].agg([
            'count', 'mean', 'std', 'min', 'max'
        ])
        print(group_stats)
        print()
        
        # ANOVA test
        groups = [group['BAG'].values for name, group in diagnosis_groups.groupby('Diagnosis')]
        if len(groups) > 1:
            f_stat, p_value = stats.f_oneway(*groups)
            print(f"ANOVA Results:")
            print(f"  F-statistic: {f_stat:.4f}")
            print(f"  p-value: {p_value:.4e}")
            
            if p_value < 0.05:
                print("  ✓ Significant difference between groups (p < 0.05)")
            else:
                print("  ✗ No significant difference between groups")
    
    def evaluate(self):
        """Complete evaluation pipeline"""
        print("\n" + "="*60)
        print("MODEL EVALUATION & BRAIN AGE GAP ANALYSIS")
        print("="*60 + "\n")
        
        # Generate predictions
        predictions, true_ages = self.predict()
        
        # Compute metrics (raw)
        print("Raw Predictions:")
        raw_metrics = self.compute_metrics(predictions, true_ages)
        for metric, value in raw_metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        # Bias correction
        print("\nApplying bias correction...")
        self.bias_corrector.fit(predictions, true_ages)
        corrected_predictions = self.bias_corrector.correct(predictions)
        
        # Compute metrics (corrected)
        print("\nBias-Corrected Predictions:")
        corrected_metrics = self.compute_metrics(corrected_predictions, true_ages)
        for metric, value in corrected_metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        # Compute Brain Age Gap
        bag = self.compute_brain_age_gap(corrected_predictions, true_ages)
        print(f"\nBrain Age Gap Statistics:")
        print(f"  Mean BAG: {bag.mean():.2f} ± {bag.std():.2f} years")
        print(f"  Median BAG: {np.median(bag):.2f} years")
        print(f"  Range: [{bag.min():.2f}, {bag.max():.2f}] years")
        
        # Get diagnoses if available
        diagnoses = self.test_df['diagnosis'].values if 'diagnosis' in self.test_df.columns else None
        
        # Generate plots
        self.plot_predictions(predictions, true_ages, corrected_predictions)
        self.plot_bag_distribution(bag, diagnoses)
        
        # Statistical analysis
        if diagnoses is not None:
            self.statistical_analysis(bag, diagnoses)
        
        # Save results
        results_df = pd.DataFrame({
            'subject_id': self.test_df['subject_id'].values,
            'chronological_age': true_ages,
            'predicted_age_raw': predictions,
            'predicted_age_corrected': corrected_predictions,
            'brain_age_gap': bag,
            'diagnosis': diagnoses if diagnoses is not None else 'Unknown'
        })
        
        results_path = os.path.join(Config.RESULTS_DIR, 'evaluation_results.csv')
        results_df.to_csv(results_path, index=False)
        print(f"\n✓ Results saved to: {results_path}")
        
        return results_df
