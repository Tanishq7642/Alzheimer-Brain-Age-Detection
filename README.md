"""
# Alzheimer's Brain Age Gap Prediction

A deep learning system for predicting brain age from MRI scans and computing Brain Age Gap (BAG) 
as a prognostic biomarker for Alzheimer's disease.

## 📋 Project Overview

This project implements a 3D ResNet18 model to predict brain age from structural MRI scans. 
The difference between predicted and chronological age (Brain Age Gap) serves as an early 
biomarker for neurodegeneration and Alzheimer's disease progression.

### Key Features
- **Brain Age Prediction**: 3D CNN (ResNet18) trained on normal aging data
- **Brain Age Gap (BAG)**: Quantitative biomarker for accelerated aging
- **Explainability**: Grad-CAM visualizations highlighting critical brain regions
- **Statistical Analysis**: Group comparisons across clinical diagnoses
- **Complete Pipeline**: From raw data to deployment-ready model

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (recommended) or CPU
- Kaggle account and API credentials

### Installation

1. **Clone/Create Project Directory**
```bash
mkdir alzheimer_brain_age
cd alzheimer_brain_age
```

2. **Create Virtual Environment**
```bash
python -m venv alzheimer_env

# Activate (Windows)
alzheimer_env\\Scripts\\activate

# Activate (Mac/Linux)
source alzheimer_env/bin/activate
```

3. **Install Dependencies**
```bash
pip install -r requirements.txt
```

4. **Setup Kaggle Credentials**
- Go to https://www.kaggle.com/
- Account Settings → Create New API Token
- Download `kaggle.json`
- Place in `~/.kaggle/` (Linux/Mac) or `C:\\Users\\<username>\\.kaggle\\` (Windows)

## 📂 Project Structure

```
alzheimer_brain_age/
├── data/
│   ├── raw/              # Downloaded dataset
│   └── processed/        # Preprocessed MRIs
├── models/               # Model checkpoints
├── results/              # Visualizations & analysis
├── logs/                 # Training logs
├── config.py            # Configuration
├── download_dataset.py  # Dataset downloader
├── preprocessing.py     # MRI preprocessing
├── dataset.py          # PyTorch Dataset
├── model.py            # 3D ResNet18
├── train.py            # Training pipeline
├── evaluate.py         # Evaluation & BAG
├── gradcam.py          # Grad-CAM visualization
├── main.py             # Main execution
└── requirements.txt    # Dependencies
```

## 🎯 Usage

### Complete Pipeline (Recommended)
```bash
python main.py --step all
```

### Step-by-Step Execution

1. **Download Dataset**
```bash
python main.py --step download
```

2. **Preprocess MRI Scans**
```bash
python main.py --step preprocess
```

3. **Train Model**
```bash
python main.py --step train
```

4. **Evaluate & Compute BAG**
```bash
python main.py --step evaluate
```

### Resume Training
If training is interrupted, simply run:
```bash
python train.py
```
The script automatically loads the last checkpoint and continues.

## 📊 Expected Outputs

### During Training
- Model checkpoints saved to `models/`
- Training history plots in `results/`
- Real-time metrics in console

### After Evaluation
- `evaluation_results.csv`: Detailed predictions for each subject
- `age_predictions.png`: Scatter plots of predicted vs actual age
- `bag_distribution.png`: BAG distribution across clinical groups
- `gradcam_sample_X.png`: Grad-CAM visualizations (5 samples)
- Statistical analysis printed to console

## ⚙️ Configuration

Edit `config.py` to customize:
- Input dimensions: `INPUT_SIZE = (160, 192, 160)`
- Batch size: `BATCH_SIZE = 4`
- Learning rate: `LEARNING_RATE = 1e-4`
- Number of epochs: `NUM_EPOCHS = 100`
- Early stopping patience: `EARLY_STOPPING_PATIENCE = 15`

## 📈 Performance Metrics

The model is evaluated using:
- **MAE (Mean Absolute Error)**: Average age prediction error
- **RMSE (Root Mean Squared Error)**: Prediction accuracy measure
- **R² Score**: Goodness of fit
- **Pearson Correlation**: Linear relationship strength

Expected performance on test set:
- MAE: 3-5 years
- R²: 0.85-0.92
- Correlation: 0.92-0.96

## 🧠 Brain Age Gap Analysis

BAG is computed as:
```
BAG = Predicted Brain Age - Chronological Age
```

Interpretation:
- **Positive BAG**: Brain appears older (accelerated aging)
- **Negative BAG**: Brain appears younger (healthy aging)
- **Larger BAG**: Associated with cognitive decline and AD risk

## 🔬 Scientific Background

### Dataset: OASIS
- **Source**: Open Access Series of Imaging Studies
- **Subjects**: 416+ participants (ages 18-96)
- **Modality**: T1-weighted structural MRI
- **Groups**: Cognitively Normal (CN), MCI, Alzheimer's (AD)

### Methodology
1. **Preprocessing**: Skull stripping, intensity normalization, resizing
2. **Model**: 3D ResNet18 architecture
3. **Training**: Huber loss for robust regression
4. **Bias Correction**: Linear correction on predictions
5. **Explainability**: Grad-CAM for visual interpretation

## 🐛 Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
- Reduce `BATCH_SIZE` in `config.py` (try 2 or 1)
- Use CPU instead: Set `DEVICE = 'cpu'` in config

**2. Kaggle API Error**
- Verify `kaggle.json` is in correct location
- Check file permissions: `chmod 600 ~/.kaggle/kaggle.json` (Linux/Mac)

**3. Dataset Structure Issues**
- Check `preprocessing.py` → `prepare_metadata()` function
- Adjust path parsing based on your dataset structure

**4. Slow Training**
- Enable GPU acceleration
- Reduce image dimensions in config
- Use fewer augmentations

## 📝 Citation

If you use this project, please cite:

```bibtex
@misc{alzheimer_brain_age_2024,
  author = {Tanishq Bansal, Ankit Sharma},
  title = {Brain Age Gap as a Prognostic Biomarker for Alzheimer's Disease},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/yourusername/alzheimer-brain-age}
}
```

## 📄 License

This project is open-source under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## 📧 Contact

- **Authors**: Tanishq Bansal, Ankit Sharma
- **Email**: your.email@example.com
- **Project**: Alzheimer's Disease Research

## 🙏 Acknowledgments

- OASIS dataset contributors
- PyTorch team
- Medical imaging community

---
**Note**: This is a research tool. Not intended for clinical diagnosis without validation.
"""