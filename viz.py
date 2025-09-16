from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
import seaborn as sns
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os
from train import embeddings_imgs

def visualize_embeddings(trainer, df, image_dir, sample_size=1000, max_identities=0):

    if max_identities:
        unique_ids = df["identity"].unique()
        selected_ids = np.random.choice(unique_ids, size=min(max_identities, len(unique_ids)), replace=False)
        df = df[df["identity"].isin(selected_ids)].reset_index(drop=True)

    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size).reset_index(drop=True)

    emb_df = embeddings_imgs(trainer.facenet, image_dir, df)
    X = emb_df.iloc[:, :128].values
    y = emb_df["identity"].astype(str).values

    # Standardize and reduce dimensions
    X_scaled = StandardScaler().fit_transform(X)
    X_reduced = PCA(n_components=50).fit_transform(X_scaled)
    X_2d = TSNE(n_components=2, init='pca', learning_rate='auto').fit_transform(X_reduced)

    return X_2d, y

def model_analysis(embeddings):

    # A list for storing model analysis results
    results = []

    # Model results analysis
    for idx, group in embeddings.groupby("cluster"):

        identity_counts = group["identity"].value_counts() 
        domain_identity = identity_counts.idxmax() # label of the maximum value
        domain_count = identity_counts.max() # maximum value
        purity = domain_count / len(group) # purity

        results.append({
            "cluster": idx,
            "domain_identity": domain_identity,
            "domain_count": domain_count,
            "total_images": len(group),
            "purity": purity
        })

    # return results in pd form 
    purity_df = pd.DataFrame(results)
    purity_df = purity_df.sort_values(by="purity", ascending=False)
    return purity_df

def cluster_plot(df, image_dir, title="Cluster Images"):

    n = len(df) 
    cols = min(5, n) # 5 imgs per row
    rows = (n + cols - 1) // cols

    plt.figure(figsize=(10, 2 * rows)) # define image size
    plt.suptitle(f"{title} with {n} images", fontsize=16)

    for idx, (_, row) in enumerate(df.iterrows()):
        file_name = row["file"]
        identity = row["identity"]
        img_path = os.path.join(image_dir, file_name) 

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.subplot(rows, cols, idx + 1)
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"ID: {identity}", fontsize=9)

    plt.tight_layout()
    plt.show()

def dist_analysis(embeddings, identity):

    selected_image = embeddings[embeddings["identity"] == identity]
    selected_counts = selected_image["cluster"].value_counts()

    # Plot the distribution of identity in other clusters
    plt.figure(figsize=(8, 4))
    plt.bar(selected_counts.index.astype(str), selected_counts.values, color='skyblue')
    plt.xlabel("Cluster ID")
    plt.ylabel("Number of Samples")
    plt.title("Clusters for Identity 2023")
    plt.grid(axis='y', linestyle='--')
    plt.tight_layout()
    plt.show()