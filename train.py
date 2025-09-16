from deepface.models.facial_recognition import Facenet  
from deepface.models.facial_recognition.Facenet import load_facenet128d_model
from deepface.commons import folder_utils
import pandas as pd
import random
from tqdm import tqdm
from PIL import Image
import numpy as np
import cv2
import os
import math
from collections import defaultdict

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_distances, pairwise_distances_argmin_min  
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.layers import Input, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Concatenate, Reshape
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score
import albumentations as A

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print("GPU Available")

augmenter = A.Compose([
    A.Rotate(limit=15, p=0.5),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, p=0.2)
])

class TripletTrainer:

    '''
    Implementation of Triplet Trainner was partly from 
    https://github.com/carlesoctav/face-recognition-with-triplet-loss-tensorflow/blob/master/script/for_training_model.py
    https://github.com/shivsondhi/Triplet-Loss/blob/master/triplet_loss_functions.py
    '''

    def __init__(self, alpha=0.2, input_shape=(160, 160, 3), margin=0.5):
        '''
        Initialize the triplet trainer class
        '''
        self.alpha = alpha
        self.input_shape = input_shape
        self.margin = margin
        self.model = None
        self.facenet = self._load_facenet()
        self._freeze_facenet()
        self._build_model()
        
        self.label_to_indices = {}
        self.image_paths = []
        self.labels = []
        self.embeddings = None

    def _load_facenet(self):
        '''
        Load the facenet model with 128 dimensions from deepface libraries,
        the model was initially trained by DeepFace library, providing the 
        weights from https://github.com/serengil/deepface_models/releases/download/v1.0/facenet_weights.h5
        '''
        return load_facenet128d_model()

    def _freeze_facenet(self):
        '''
        Freeze layers for fine-tuning except last 4 layers
        '''
        for layer in self.facenet.layers[:-4]:
            layer.trainable = False
    
    def summary(self):
        return self.model.summary()

    def _triplet_loss(self, y_true, y_pred):
        '''
        The triplet loss is defined as:
        '''
        anchor, positive, negative = y_pred[:, 0], y_pred[:, 1], y_pred[:, 2]
        pos_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
        neg_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)
        loss_ = pos_dist - neg_dist + self.margin
        return tf.reduce_mean(tf.maximum(loss_, 0.0))

    def _build_model(self):
        '''
        Build the anchor, positive img, negative image pair
        '''
        input_anchor = Input(shape=self.input_shape, name="anchor")
        input_positive = Input(shape=self.input_shape, name="positive")
        input_negative = Input(shape=self.input_shape, name="negative")

        emb_anchor = self.facenet(input_anchor)
        emb_positive = self.facenet(input_positive)
        emb_negative = self.facenet(input_negative)

        merged = Concatenate(axis=1)([
            Reshape((1, 128))(emb_anchor),
            Reshape((1, 128))(emb_positive),
            Reshape((1, 128))(emb_negative)
        ])

        self.model = Model(inputs=[input_anchor, input_positive, input_negative], outputs=merged)
        self.model.compile(optimizer='adam', loss=self._triplet_loss)

    def preprocess_image(self, path):
        '''
        preprocessing the images
        '''
        image = cv2.imread(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        augmented = augmenter(image=image)
        image = augmented['image']

        image = cv2.resize(image, self.input_shape[:2])
        image = image.astype('float32') / 255.0
        return image
    
    def _prepare_index_dicts(self, image_paths, labels):
        self.label_to_indices = defaultdict(list)
        for idx, label in enumerate(labels):
            self.label_to_indices[label].append(idx)
        self.image_paths = image_paths
        self.labels = labels
        self.all_labels = list(self.label_to_indices.keys())
        
        # embedding the pretraining
        batch_size = 64
        embeddings = []
        for i in tqdm(range(0, len(image_paths), batch_size), desc="Embeddings"):
            batch_paths = image_paths[i:i+batch_size]
            batch_imgs = [self.preprocess_image(path) for path in batch_paths]
            batch_tensor = np.array(np.stack(batch_imgs, axis=0), dtype=np.float32)
            emb_batch = self.facenet.predict(batch_tensor, verbose=0)
            embeddings.extend(emb_batch)
        self.embeddings = np.array(embeddings)

    def generate_triplet_batch(self, batch_size=32):
        while True:
            anchor_images, positive_images, negative_images = [], [], []

            # calcluate all the distances
            distances = cosine_distances(self.embeddings)

            for _ in range(batch_size):
                anchor_idx = random.randint(0, len(self.image_paths) - 1)
                anchor_label = self.labels[anchor_idx]
                anchor_path = self.image_paths[anchor_idx]

                # choose the positive sample with farest distance
                pos_candidates = self.label_to_indices[anchor_label]
                pos_candidates = [i for i in pos_candidates if i != anchor_idx]
                if not pos_candidates:
                    continue
                pos_distances = distances[anchor_idx][pos_candidates]
                pos_idx = pos_candidates[np.argmax(pos_distances)]  # choose the positive sample with greatest distance
                pos_path = self.image_paths[pos_idx]

                # choose the negative sample with nearest distance
                neg_candidates = []
                for label in self.all_labels:
                    if label != anchor_label:
                        neg_candidates.extend(self.label_to_indices[label])
                neg_distances = distances[anchor_idx][neg_candidates]
                neg_idx = neg_candidates[np.argmin(neg_distances)]  # choose the negative sample with closest distance
                neg_path = self.image_paths[neg_idx]

                anchor_images.append(self.preprocess_image(anchor_path))
                positive_images.append(self.preprocess_image(pos_path))
                negative_images.append(self.preprocess_image(neg_path))

            yield (
                (np.array(anchor_images), np.array(positive_images), np.array(negative_images)),
                np.zeros((batch_size,))
            )

    def train(self, image_paths, labels, epochs=50, batch_size=2, steps_per_epoch=100):
        self._prepare_index_dicts(image_paths, labels)

        dataset = tf.data.Dataset.from_generator(
            lambda: self.generate_triplet_batch(batch_size),
            output_signature=(
                (
                    tf.TensorSpec(shape=(None, *self.input_shape), dtype=tf.float32),
                    tf.TensorSpec(shape=(None, *self.input_shape), dtype=tf.float32),
                    tf.TensorSpec(shape=(None, *self.input_shape), dtype=tf.float32),
                ),
                tf.TensorSpec(shape=(None,), dtype=tf.float32)
            )
        ).prefetch(tf.data.AUTOTUNE)

        callbacks = [
            EarlyStopping(monitor='loss', patience=5, restore_best_weights=True, verbose=1)
        ]

        print(f"Training: {epochs} epochs, batch_size={batch_size}, steps_per_epoch={steps_per_epoch}")
        self.model.fit(
            dataset,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            callbacks=callbacks,
            verbose=1
        )

def preprocess_image(img_path, target_size=(160, 160)):

    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Failed to load image from {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img / 255.0
    return img

def embeddings_imgs(model, image_dir, df, batch_size=64):
    file_names, labels_1, embeddings = [], [], []

    image_paths = [os.path.join(image_dir, f) for f in df["file"]]
    labels = df["identity"].tolist()

    total_images = len(image_paths)
    total_batches = math.ceil(total_images / batch_size)

    for i in tqdm(range(0, total_images, batch_size), total=total_batches, desc="Embeddings"):
        batch_paths = image_paths[i:i+batch_size]
        batch_imgs = []
        for path in batch_paths:
            img_tensor = preprocess_image(path)
            batch_imgs.append(img_tensor)

        batch_tensor = np.array(batch_imgs, dtype=np.float32)
        emb_batch = model.predict(batch_tensor, verbose=0)
        embeddings.extend(emb_batch)

        file_names += [os.path.basename(p) for p in batch_paths]
        labels_1 += labels[i:i+batch_size]

    # Save the embeddings to a dataframe
    embedding_df = pd.DataFrame(embeddings)
    embedding_df["file"] = file_names
    embedding_df["identity"] = labels_1
    return embedding_df

def eval_metrics(df_emb):
    ari = adjusted_rand_score(df_emb["identity"], df_emb["cluster"])
    nmi = normalized_mutual_info_score(df_emb["identity"], df_emb["cluster"])
    print(f"ARI: {ari:.4f}, NMI: {nmi:.4f}")

# the k-center greedy method
def k_center_greedy(X, budget, selected_sample=None):
    n_samples = X.shape[0]

    # if no selected sample, randomly choose a sample
    if selected_sample is None or len(selected_sample) == 0:
        selected_sample = [np.random.randint(0, n_samples)]

    # calculate all cosine distance to the selected samples
    selected = list(selected_sample)
    min_distances = cosine_distances(X, X[selected]).min(axis=1)

    # if not meet the budget, continous add samples in
    for _ in range(budget):
        idx = np.argmax(min_distances)
        selected.append(idx)
        new_dist = cosine_distances(X, X[[idx]]).reshape(-1)
        min_distances = np.minimum(min_distances, new_dist)

    return list(set(selected) - set(selected_sample))

def baseline_model(model, train_df, test_df, image_dir):
    emb_train = embeddings_imgs(model, image_dir, train_df)
    emb_test = embeddings_imgs(model, image_dir, test_df)

    X_train = emb_train.iloc[:, :128].values
    k_train = train_df["identity"].nunique()
    X_test = emb_test.iloc[:, :128].values
    k_test = test_df["identity"].nunique()

    kmeans_train = KMeans(n_clusters=k_train, random_state=42)
    emb_train["cluster"] = kmeans_train.fit_predict(X_train)
    kmeans_test = KMeans(n_clusters=k_test, random_state=42)
    emb_test["cluster"] = kmeans_test.fit_predict(X_test)

    print("Train clustering:")
    eval_metrics(emb_train)
    print("Test clustering:")
    eval_metrics(emb_test)

    return emb_train, emb_test

def active_learning_train_val(trainer, train_df, val_df, image_dir, round_n=20, uncertain_n=None):
    batch_size = 8
    selected_image_paths, selected_labels = [], []
    total_train_samples = len(train_df)
    selected_samples = set()
    uncertain_n = int(total_train_samples * 0.05)  # 5% of training data
    max_samples = int(total_train_samples * 1)  # Maximum 40% of training data

    for r in range(round_n):
        print(f'\n=== Round {r+1} ===')

        # Check if total selected samples exceed 40% limit
        if len(selected_image_paths) >= max_samples:
            print(f"Reached maximum sample limit ({max_samples} samples). Stopping active learning.")
            break

        # Calculate remaining samples to select in this round
        remaining_samples = max_samples - len(selected_image_paths)
        current_uncertain_n = min(uncertain_n, remaining_samples)

        # Train the clustering model and get training result
        df_emb_train, df_emb_val = baseline_model(trainer.facenet, train_df, val_df, image_dir)
        df_emb_train = df_emb_train[~df_emb_train["file"].isin(selected_samples)]
        df_emb_train = df_emb_train.reset_index(drop=True)

        # Select certain samples and generate embeddings and cluster
        X = df_emb_train.iloc[:, :128].values
        selected_idx = k_center_greedy(X, current_uncertain_n)
        df_emb_train["selected"] = False
        df_emb_train.loc[selected_idx, "selected"] = True
        df_uncert = df_emb_train[df_emb_train["selected"]].copy()

        # Select uncertain samples and ask for human annotation
        new_files = df_uncert["file"].tolist()
        new_labels = df_uncert["identity"].tolist()
        new_paths = [os.path.join(image_dir, f) for f in new_files]

        selected_image_paths += new_paths
        selected_labels += new_labels
        selected_samples.update(new_files)

        # Train the model with selected samples
        steps_per_epoch = max(1, len(selected_image_paths) // batch_size)
        trainer.train(
            selected_image_paths,
            selected_labels,
            epochs=50,
            batch_size=batch_size,
            steps_per_epoch=steps_per_epoch
        )

    return trainer

# Data preprocessing
train_df = pd.read_csv("train.csv")
val_df = pd.read_csv("val.csv")
test_df = pd.read_csv("test.csv")
image_dir = "./img_align_celeba/"

# Initialize model
trainer = TripletTrainer()

# Run active learning with pseudo-labels
trainer = active_learning_train_val(
    trainer,
    train_df=train_df,
    val_df=val_df,
    image_dir=image_dir,
    round_n=20,
    uncertain_n=None  # Will be calculated as 5% of train data
)

emb_tuned = embeddings_imgs(trainer.facenet, image_dir, test_df)

# take the first 128 dimensions as features
X_test = emb_tuned.iloc[:, :128].values
k_test = test_df["identity"].nunique()

# Apply kmeans to test dataset
kmeans = KMeans(n_clusters=k_test, random_state=42)
cluster_labels = kmeans.fit_predict(X_test)

# Add the fine-tuned results
emb_tuned["cluster"] = cluster_labels
ari = adjusted_rand_score(emb_tuned["identity"], emb_tuned["cluster"])
nmi = normalized_mutual_info_score(emb_tuned["identity"], emb_tuned["cluster"])

# Basline model result
emb_base = embeddings_imgs(load_facenet128d_model(), image_dir, test_df)

# Add baseline model result
emb_base["cluster"] = cluster_labels
ari_base = adjusted_rand_score(emb_base["identity"], emb_base["cluster"])
nmi_base = normalized_mutual_info_score(emb_base["identity"], emb_base["cluster"])

print(f"Baseline_model: Test Set Clustering ARI: {ari_base:.4f}, NMI: {nmi_base:.4f}")
print(f"After Finetune: Test Set Clustering ARI: {ari:.4f}, NMI: {nmi:.4f}")