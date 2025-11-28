import os
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy import ndimage
from sklearn.preprocessing import StandardScaler
import pandas as pd
from tqdm import tqdm
from config import Config
from pathlib import Path

class MRIPreprocessor:
    def __init__(self):
        self.target_size = Config.INPUT_SIZE
        
    def skull_strip(self, image_array):
        """
        Simple skull stripping using Otsu thresholding
        For production, consider using BET (FSL) or ANTs
        """
        # Apply Otsu thresholding
        threshold = np.percentile(image_array[image_array > 0], 10)
        mask = image_array > threshold
        
        # Morphological operations to clean mask
        mask = ndimage.binary_fill_holes(mask)
        mask = ndimage.binary_erosion(mask, iterations=2)
        mask = ndimage.binary_dilation(mask, iterations=2)
        
        return image_array * mask
    
    def intensity_normalization(self, image_array):
        """Z-score normalization"""
        non_zero = image_array[image_array > 0]
        if len(non_zero) == 0:
            return image_array
        
        mean = non_zero.mean()
        std = non_zero.std()
        
        if std == 0:
            return image_array
        
        normalized = np.zeros_like(image_array)
        normalized[image_array > 0] = (image_array[image_array > 0] - mean) / std
        
        return normalized
    
    def resize_image(self, image_array):
        """Resize to target dimensions"""
        zoom_factors = [
            t / s for t, s in zip(self.target_size, image_array.shape)
        ]
        resized = ndimage.zoom(image_array, zoom_factors, order=1)
        return resized
    
    def preprocess_single_mri(self, file_path):
        """Complete preprocessing pipeline for one MRI scan"""
        try:
            # Load NIfTI file
            img = nib.load(file_path)
            image_array = img.get_fdata()
            
            # Preprocessing steps
            image_array = self.skull_strip(image_array)
            image_array = self.intensity_normalization(image_array)
            image_array = self.resize_image(image_array)
            
            return image_array
            
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
            return None
    
    def process_dataset(self, metadata_df):
        """Process all MRI scans in the dataset"""
        processed_data = []
        
        print("\n🔄 Preprocessing MRI scans...")
        
        for idx, row in tqdm(metadata_df.iterrows(), total=len(metadata_df)):
            file_path = row['file_path']
            
            if not os.path.exists(file_path):
                print(f"⚠ File not found: {file_path}")
                continue
            
            # Preprocess
            processed = self.preprocess_single_mri(file_path)
            
            if processed is not None:
                # Save processed data
                save_path = os.path.join(
                    Config.PROCESSED_DATA_DIR,
                    f"processed_{idx}.npy"
                )
                np.save(save_path, processed)
                
                processed_data.append({
                    'processed_path': save_path,
                    'age': row['age'],
                    'diagnosis': row.get('diagnosis', 'CN'),
                    'subject_id': row.get('subject_id', idx)
                })
        
        # Create processed metadata
        processed_df = pd.DataFrame(processed_data)
        processed_df.to_csv(
            os.path.join(Config.PROCESSED_DATA_DIR, 'metadata.csv'),
            index=False
        )
        
        print(f"✓ Processed {len(processed_data)} scans successfully")
        return processed_df

def prepare_metadata():
    """
    Prepare metadata from the downloaded OASIS dataset.
    This version:
    - Reads oasis_cross-sectional.csv
    - Extracts true age and CDR for each subject
    - Matches them to NIfTI files by subject ID (e.g. OAS1_0001)
    """
    print("\n📋 Preparing metadata...")

    mri_root = Path(Config.RAW_DATA_DIR)

    if not mri_root.exists():
        print(f"⚠ RAW_DATA_DIR does not exist: {mri_root}")
        return None

    # ---- 1. Locate OASIS metadata CSV somewhere under RAW_DATA_DIR ----
    candidates = list(mri_root.rglob("oasis_cross-sectional.csv"))
    if len(candidates) == 0:
        print("⚠ Could not find 'oasis_cross-sectional.csv' anywhere under:")
        print(f"   {mri_root}")
        print("\nHere are some example files that DO exist (for debugging):")
        existing = list(mri_root.rglob("*"))[:30]
        for p in existing:
            print("  -", p)
        return None

    csv_path = candidates[0]
    print(f"📄 Loading OASIS metadata from: {csv_path}")
    df_meta = pd.read_csv(csv_path)

    # Try to detect column names (make it robust to slight variations)
    def find_col(candidates):
        for c in df_meta.columns:
            if c.lower() in [name.lower() for name in candidates]:
                return c
        return None

    id_col = find_col(["ID", "Subject_ID", "Subject ID"])
    age_col = find_col(["Age", "age"])
    cdr_col = find_col(["CDR", "cdr"])

    if id_col is None or age_col is None:
        print("⚠ Could not find required columns in metadata CSV.")
        print(f"Available columns: {list(df_meta.columns)}")
        return None

    # Normalize subject IDs in CSV to match filename convention: OAS1_0001
    df_meta["Subject_ID"] = (
        df_meta[id_col]
        .astype(str)
        .str.strip()
        .str.split("_")
        .str[:2]
        .str.join("_")
    )
    meta_lookup = df_meta.set_index("Subject_ID")

    print(f"✓ Metadata loaded for {len(meta_lookup)} subjects")

    # ---- 2. Find all NIfTI files ----
    nii_files = list(mri_root.rglob("*.nii")) + list(mri_root.rglob("*.nii.gz"))

    if len(nii_files) == 0:
        print("⚠ No MRI files (.nii / .nii.gz) found under:")
        print(f"   {mri_root}")
        return None

    print(f"🧠 Found {len(nii_files)} NIfTI files")

    data_records = []
    skipped_no_meta = 0
    skipped_no_age = 0

    for fp in nii_files:
        fp = Path(fp)

        # Filenames look like:
        #   OAS1_0001_MR1_mpr_n4_anon_sbj_111_normalised.nii
        # → subject ID is "OAS1_0001"
        parts = fp.name.split("_")
        if len(parts) < 2:
            print(f"⚠ Unexpected filename format, skipping: {fp.name}")
            continue

        subj_id = "_".join(parts[:2])  # e.g. "OAS1_0001"

        if subj_id not in meta_lookup.index:
            skipped_no_meta += 1
            continue

        row = meta_lookup.loc[subj_id]
        age = row[age_col]
        if isinstance(age, pd.Series):
            age = age.iloc[0]

        # Skip if age is missing
        if pd.isna(age):
            skipped_no_age += 1
            continue

        # Diagnosis from CDR if available
        diagnosis = "CN"
        if cdr_col is not None:
            cdr = row[cdr_col]
            try:
                cdr_val = float(cdr)
            except (TypeError, ValueError):
                cdr_val = 0.0
            diagnosis = "CN" if cdr_val == 0.0 else "Impaired"

        data_records.append({
            "file_path": str(fp),
            "age": float(age),
            "diagnosis": diagnosis,
            "subject_id": subj_id,
        })

    print(f"✓ Matched {len(data_records)} MRI scans with valid metadata")
    if skipped_no_meta > 0:
        print(f"  ⚠ Skipped {skipped_no_meta} files with no matching subject in CSV")
    if skipped_no_age > 0:
        print(f"  ⚠ Skipped {skipped_no_age} files with missing age")

    if not data_records:
        print("⚠ No scans with valid metadata – cannot proceed.")
        return None

    metadata_df = pd.DataFrame(data_records)
    print("\n🔎 Metadata preview:")
    print(metadata_df.head())

    return metadata_df

if __name__ == "__main__":
    Config.create_directories()
    
    # Prepare metadata
    metadata = prepare_metadata()
    
    if metadata is not None:
        # Preprocess dataset
        preprocessor = MRIPreprocessor()
        processed_df = preprocessor.process_dataset(metadata)
        
        print("\n✓ Preprocessing complete!")
        print(f"📁 Processed data saved to: {Config.PROCESSED_DATA_DIR}")