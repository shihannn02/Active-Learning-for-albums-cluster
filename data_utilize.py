import pandas as pd
import random
import argparse

import numpy as np

def generate_subset(input_path, output_path, num_classes=80, min_sample=2, 
                   val_ratio=0.1, test_ratio=0.1):
    """
    Generate a random identity subset from CelebA identity file with 8:1:1 train/val/test split
    """
    data = pd.read_csv(input_path, sep=' ', header=None, names=['file', 'identity'])
    
    print(f"Original Total: {len(data)}, Classes: {len(data['identity'].unique())}")
    
    # Filter identities with at least 2 samples
    identity_counts = data["identity"].value_counts()
    valid_ids = identity_counts[identity_counts >= min_sample].index
    data = data[data["identity"].isin(valid_ids)]
    
    # Select random subset of classes
    unique_ids = data['identity'].unique()
    selected_ids = random.sample(list(unique_ids), min(num_classes, len(unique_ids)))
    data_selected = data[data['identity'].isin(selected_ids)].reset_index(drop=True)
    
    # Split identities for train/val/test 
    all_ids = data_selected["identity"].unique()
    np.random.shuffle(all_ids)
    
    n_test = int(test_ratio * len(all_ids))
    n_val = int(val_ratio * len(all_ids))
    
    test_ids = all_ids[:n_test]
    val_ids = all_ids[n_test:n_test+n_val]
    train_ids = all_ids[n_test+n_val:]
    
    train_df = data_selected[data_selected["identity"].isin(train_ids)].reset_index(drop=True)
    val_df = data_selected[data_selected["identity"].isin(val_ids)].reset_index(drop=True)
    test_df = data_selected[data_selected["identity"].isin(test_ids)].reset_index(drop=True)
    
    # Print statistics
    counts = data_selected['identity'].value_counts()
    print(f"Final dataset - Total: {len(data_selected)}, Classes: {len(selected_ids)}")
    print(f"Max samples per class: {counts.max()}, Min samples per class: {counts.min()}")
    print(f"Train: {len(train_df)} samples, {len(train_df['identity'].unique())} classes")
    print(f"Val: {len(val_df)} samples, {len(val_df['identity'].unique())} classes")
    print(f"Test: {len(test_df)} samples, {len(test_df['identity'].unique())} classes")
    
    # Save train/val/test splits
    train_df.to_csv(f"train.csv", index=False)
    val_df.to_csv(f"val.csv", index=False)
    test_df.to_csv(f"test.csv", index=False)
    
    # Also save complete dataset
    data_selected.to_csv(output_path, index=False)
    
    return train_df, val_df, test_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate subset of CelebA identities with train/val/test split")
    parser.add_argument("--input", type=str, default="identity_CelebA.txt", help="Input identity file path")
    parser.add_argument("--output", type=str, default="identity_CelebA_sub.csv", help="Output CSV file")
    parser.add_argument("--num_classes", type=int, default=50, help="Number of classes to sample")
    parser.add_argument("--min_samples", type=int, default=2, help="Minimum samples per class")

    args = parser.parse_args()
    train_df, val_df, test_df = generate_subset(args.input, args.output, args.num_classes, args.min_samples)