from sklearn.metrics.pairwise import cosine_distances
import numpy as np

def entropy_based(X_emb, cluster_labels, n_neighbors=10):

    # calculate the cosine distance between all samples
    D = cosine_distances(X_emb)
    uncertainties = np.zeros(len(X_emb))

    for i in range(len(X_emb)):

        # current cluster label
        current = cluster_labels[i]

        # find samples in the same cluster
        same_cluster = np.where(cluster_labels == current)[0]
        same_cluster = same_cluster[same_cluster != i]

        # if no other samples, give the highest uncertainty
        if len(same_cluster) == 0:
            uncertainties[i] = 2
            continue

        # choose the top k samples accrod to the dist
        dists = D[i][same_cluster]
        top_k_idx = np.argsort(dists)[:min(n_neighbors, len(dists))]
        selected_dists = dists[top_k_idx]

        # calculate the uncertainty as entropy
        prob = selected_dists / (selected_dists.sum() + 1e-8)
        entropy = -np.sum(prob * np.log(prob + 1e-8))
        uncertainties[i] = entropy

    return uncertainties

def margin_based(X, cluster_labels):

    # calculate the cosine distance between all samples
    D = cosine_distances(X)  
    margins = np.zeros(len(X))

    for i in range(len(X)):

        # current cluster label
        current = cluster_labels[i]

        # find the intra and inter distance
        intra_idx = np.where((cluster_labels == current) & (np.arange(len(X)) != i))[0]
        inter_idx = np.where(cluster_labels != current)[0]

        if len(intra_idx) == 0 or len(inter_idx) == 0:
            margins[i] = np.inf
            continue
        
        # cal the average distance
        intra_dist = D[i, intra_idx].mean()
        inter_dist = D[i, inter_idx].mean()

        # return the margin
        margins[i] = inter_dist - intra_dist  

    return margins