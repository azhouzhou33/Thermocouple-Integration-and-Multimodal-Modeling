import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.ensemble import GradientBoostingRegressor, AdaBoostRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from sklearn.model_selection import cross_val_score, KFold, train_test_split
from keras.applications.resnet50 import ResNet50, preprocess_input
from keras.preprocessing import image
from keras.models import Model
from keras.layers import GlobalAveragePooling2D
import os
from sklearn.metrics import mutual_info_score
import seaborn as sns
import time
import argparse
from pathlib import Path

def initialize_model():
    # Initialize ResNet50 backbone and extract 2048-dim features via global average pooling
    base_model = ResNet50(weights='imagenet', include_top=False)
    gap = GlobalAveragePooling2D()(base_model.output)
    return Model(inputs=base_model.input, outputs=gap)

def extract_features(img_path, model):
    # Load and preprocess a single image, then run feature extraction
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    features = model.predict(x)
    return features.flatten()

def extract_features_for_dataset(df, img_dir, model):
    image_features = []
    for image_id in df['image_id']:
        img_path = os.path.join(img_dir, f"temperature_distribution_{image_id}.png")
        if os.path.exists(img_path):
            features = extract_features(img_path, model)
            image_features.append(features)
        else:
            print(f"[WARN] Image file not found: {img_path}")
            # Use a 2048-dim zero vector to match GAP output shape
            image_features.append(np.zeros(shape=(2048,)))
    return np.array(image_features)

def preprocess_data(df, img_dir, model, label_column='molten_iron_temp'):
    # Extract image features and standardize tabular features/labels, then concatenate
    image_features = extract_features_for_dataset(df, img_dir, model)
    print('[INFO] image_features shape:', image_features.shape)
    scaler_x = StandardScaler()
    scaled_features = scaler_x.fit_transform(df.drop(['image_id', label_column], axis=1))
    scaler_y = StandardScaler()
    scaled_labels = scaler_y.fit_transform(df[label_column].values.reshape(-1, 1)).flatten()
    X_combined = np.concatenate((scaled_features, image_features), axis=1)
    return X_combined, scaled_labels, scaler_x, scaler_y

def apply_pca(X, n_components=0.99):
    pca = PCA(n_components=n_components)
    features_pca = pca.fit_transform(X)
    print('[INFO] features_pca shape:', features_pca.shape)
    return features_pca, pca
from sklearn.decomposition import KernelPCA

def apply_kernel_pca(X, n_components=40, kernel='rbf'):
    kpca = KernelPCA(n_components=n_components, kernel=kernel)
    features_kpca = kpca.fit_transform(X)
    print('features_kpca', features_kpca.shape)
    return features_kpca, kpca


def fuzzy_clustering(features_pca, n_clusters=3, m=2.0):
    cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
        features_pca.T, n_clusters, m, error=0.005, maxiter=1000
    )
    clusters = np.argmax(u, axis=0)
    return clusters, cntr

from scipy.spatial.distance import cdist

def assign_clusters_to_test_data(pca, cntr, X_test):
    test_features_pca = pca.transform(X_test)
    distances = cdist(test_features_pca, cntr, 'euclidean')
    test_clusters = np.argmin(distances, axis=1)
    return test_clusters, test_features_pca





def plot_clustering_results(features_pca, clusters, cntr):
    """
    Plot Fuzzy C-Means clustering results on top-2 PCA components.
    :param features_pca: PCA-transformed features (train).
    :param clusters: Cluster labels for each training sample.
    :param cntr: Cluster centroids in PCA space.
    """
    # Colors per cluster
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'orange']

    plt.figure(figsize=(10, 8))

    # Draw points of each cluster
    for i in range(len(cntr)):
        # Select points belonging to cluster i
        points = features_pca[clusters == i]
        plt.scatter(points[:, 0], points[:, 1], s=30, c=colors[i], label=f'Cluster {i}')

    # Draw centroids
    plt.scatter(cntr[:, 0], cntr[:, 1], s=100, c='black', marker='X', label='Centroids')

    plt.title('Fuzzy C-Means Clustering Results')
    plt.xlabel('PCA Feature 1')
    plt.ylabel('PCA Feature 2')
    plt.legend()
    plt.show()


def train_models(X, y, clusters):
    start_time = time.time()  # Start time for training

    models = []
    cv_scores = []
    base_models = []

    cluster_learners = {
        0: [('ERT', ExtraTreesRegressor()),
            ('KNN', KNeighborsRegressor(n_neighbors=4)),
            ('CatBoost', CatBoostRegressor(verbose=0)),
            ('LightGBM', LGBMRegressor())
            ],
        1: [('Ridge', Ridge(alpha=1.0)),
            ('XGBoost', XGBRegressor()),
            ('KNN', KNeighborsRegressor(n_neighbors=4)),
            ('ERT', ExtraTreesRegressor())
            ],
        2: [('KNN', KNeighborsRegressor(n_neighbors=4)),
            ('LightGBM', LGBMRegressor()),
            ('CatBoost', CatBoostRegressor(verbose=0)),
            ('ERT', ExtraTreesRegressor()),
            ('GBRT', GradientBoostingRegressor(n_estimators=100))
            ]
    }

    for cluster in np.unique(clusters):
        indices = np.where(clusters == cluster)[0]
        X_cluster = X[indices]
        y_cluster = y[indices]
        n_splits = min(5, X_cluster.shape[0])
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        # Select base learners based on cluster
        base_learners = cluster_learners.get(cluster)

        meta_learner = RandomForestRegressor()
        model = StackingRegressor(estimators=base_learners, final_estimator=meta_learner)

        if X_cluster.shape[0] > 1:
            model.fit(X_cluster, y_cluster)
            models.append(model)
            # Save and evaluate each base model
            for name, base_model in base_learners:
                base_model.fit(X_cluster, y_cluster)
                scores = cross_val_score(base_model, X_cluster, y_cluster, cv=kf, scoring='r2')
                cv_scores.append((name, np.mean(scores), np.std(scores)))
                base_models.append((cluster, name, base_model))
        else:
            print(f"[WARN] Cluster {cluster} has too few samples for cross-validation.")

    elapsed_time = time.time() - start_time  # End time for training
    print(f"Training took {elapsed_time:.2f} seconds.")

    return models, cv_scores, base_models


def evaluate_base_models(X_test, y_test, base_models, pca, scaler_y, test_clusters):
    errors = []
    model_names = []

    # No PCA transform needed if X_test already in PCA space
    for cluster, name, model in base_models:
        indices = np.where(test_clusters == cluster)[0]
        if len(indices) > 0:
            X_test_cluster = X_test[indices]
            y_test_cluster = y_test[indices]
            predictions_cluster = model.predict(X_test_cluster)
            test_predictions_rescaled = scaler_y.inverse_transform(predictions_cluster.reshape(-1, 1)).flatten()
            test_actuals_rescaled = scaler_y.inverse_transform(y_test_cluster.reshape(-1, 1)).flatten()
            errors.append(test_predictions_rescaled - test_actuals_rescaled)
            model_names.append(f"{name}_cluster_{cluster}")
    return errors, model_names



def calculate_mutual_information(errors, model_names):
    n_models = len(errors)
    mi_matrix = np.zeros((n_models, n_models))

    for i in range(n_models):
        for j in range(n_models):
            if i != j:
                # Compute mutual information between error arrays
                mi_matrix[i, j] = mutual_info_score(errors[i], errors[j])
            else:
                mi_matrix[i, j] = 0  # Skip self-information

    mi_df = pd.DataFrame(mi_matrix, index=model_names, columns=model_names)
    return mi_df


def plot_heatmap(mi_matrix):
    plt.figure(figsize=(10, 8))
    sns.heatmap(mi_matrix, annot=True, cmap='coolwarm')
    plt.title('Mutual Information Heatmap Among Base Models')
    plt.show()


# 后续步骤：使用models进行预测、评估模型性能等
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist

def evaluate_models(X_test, y_test, models, cntr, pca, scaler_y, output_csv_path=None, error_threshold=10):
    start_time = time.time()  # Start time for testing

    # Project X_test to PCA feature space
    test_features_pca = pca.transform(X_test)

    # Compute distances to cluster centroids
    distances = cdist(test_features_pca, cntr, 'euclidean')

    # Assign cluster with minimum distance
    test_clusters = np.argmin(distances, axis=1)

    # Initialize prediction array
    all_test_predictions = np.zeros(len(X_test))

    for i, model in enumerate(models):
        indices = np.where(test_clusters == i)[0]
        if len(indices) > 0:
            X_test_cluster = test_features_pca[indices]
            # Predict for that cluster
            predictions_cluster = model.predict(X_test_cluster)
            # Place back to the corresponding positions
            all_test_predictions[indices] = predictions_cluster

    # Inverse-transform predictions and ground truth for evaluation
    test_predictions_rescaled = scaler_y.inverse_transform(all_test_predictions.reshape(-1, 1)).flatten()
    test_actuals_rescaled = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
    # Build a DataFrame for saving
    data = {

        'Actual': test_actuals_rescaled,
        'Prediction': test_predictions_rescaled
    }
    df = pd.DataFrame(data)

    # Save predictions if a path is provided
    if output_csv_path is not None:
        Path(output_csv_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv_path, index=False)

    # 计算评估指标
    r2 = r2_score(test_actuals_rescaled, test_predictions_rescaled)
    mae = mean_absolute_error(test_actuals_rescaled, test_predictions_rescaled)
    rmse = np.sqrt(mean_squared_error(test_actuals_rescaled, test_predictions_rescaled))
    errors = np.abs(test_predictions_rescaled - test_actuals_rescaled)
    hit_rate = np.mean(errors <= error_threshold) * 100

    print(f"R2 score: {r2:.2f}")
    print(f"Mean Absolute Error: {mae:.2f}")
    print(f"Root Mean Squared Error: {rmse:.2f}")
    print(f"Hit rate (within ±10 units): {hit_rate:.2f}%")

    elapsed_time = time.time() - start_time  # End time for testing
    print(f"Testing took {elapsed_time:.2f} seconds.")

    # Scatter: predictions vs actuals
    plt.figure(figsize=(10, 6))
    plt.scatter(test_actuals_rescaled, test_predictions_rescaled, label='Predictions vs. Actuals')
    plt.plot([test_actuals_rescaled.min(), test_actuals_rescaled.max()],
             [test_actuals_rescaled.min(), test_actuals_rescaled.max()], 'k--', lw=2, label='Ideal Line')
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title('Actual vs. Predicted')
    plt.legend()
    plt.show()

    # Line chart: trend comparison
    plt.figure(figsize=(14, 7))
    plt.plot(test_actuals_rescaled, label='Actual Values', color='blue', marker='o', linestyle='-', markersize=5)
    plt.plot(test_predictions_rescaled, label='Predicted Values', color='red', marker='x', linestyle='--', markersize=5)
    plt.title('Trend of Actual vs. Predicted Values')
    plt.xlabel('Sample Index')
    plt.ylabel('Value')
    plt.legend()
    plt.show()

    return r2, mae, hit_rate


def main():
    parser = argparse.ArgumentParser(description='FFC-Stacking pipeline')
    parser.add_argument('--data_dir', type=str, required=True, help='Directory containing images')
    parser.add_argument('--labels_file', type=str, required=True, help='Path to labels file (.xlsx or .csv)')
    parser.add_argument('--label_column', type=str, default='molten_iron_temp', help='Target column name')
    parser.add_argument('--test_size', type=float, default=0.2, help='Test size ratio for split')
    parser.add_argument('--random_state', type=int, default=42, help='Random seed')
    parser.add_argument('--n_clusters', type=int, default=3, help='Number of clusters for FCM')
    parser.add_argument('--pca_components', type=float, default=0.99, help='PCA n_components (float for variance ratio)')
    parser.add_argument('--output_dir', type=str, default='outputs', help='Directory to save predictions and artifacts')
    parser.add_argument('--predictions_filename', type=str, default='predictions.csv', help='Predictions CSV filename')
    parser.add_argument('--error_threshold', type=float, default=10.0, help='Absolute error threshold for hit rate')
    args = parser.parse_args()

    np.random.seed(args.random_state)

    start_time = time.time()  # Start time for initial data processing

    # Initialize CNN feature extractor
    model_feature = initialize_model()

    # Load labels table (support .xlsx or .csv)
    labels_path = Path(args.labels_file)
    if labels_path.suffix.lower() in ['.xlsx', '.xls']:
        df = pd.read_excel(labels_path)
    else:
        df = pd.read_csv(labels_path)

    # Add image ids starting from 1 to match naming convention
    df['image_id'] = list(range(1, len(df) + 1))

    # Shuffle and split
    df_shuffled = df.sample(frac=1, random_state=args.random_state).reset_index(drop=True)
    df_train, df_test = train_test_split(df_shuffled, test_size=args.test_size, random_state=args.random_state, shuffle=True)

    # Preprocess to build combined features
    X_train, y_train, scaler_x, scaler_y = preprocess_data(df_train, args.data_dir, model_feature, label_column=args.label_column)
    X_test, y_test, _, _ = preprocess_data(df_test, args.data_dir, model_feature, label_column=args.label_column)

    total_preprocessing_time = time.time() - start_time
    print(f"[INFO] Data loading + preprocessing took {total_preprocessing_time:.2f} seconds.")

    # PCA
    start_time_pca = time.time()
    features_pca_train, pca = apply_pca(X_train, n_components=args.pca_components)
    features_pca_test = pca.transform(X_test)
    pca_time = time.time() - start_time_pca
    print(f"[INFO] PCA processing took {pca_time:.2f} seconds.")

    # Fuzzy C-means clustering
    clustering_start_time = time.time()
    clusters_train, cntr = fuzzy_clustering(features_pca_train, n_clusters=args.n_clusters)
    clustering_time = time.time() - clustering_start_time
    print(f"[INFO] Clustering took {clustering_time:.2f} seconds.")

    # Optional: visualize clustering
    plot_clustering_results(features_pca_train, clusters_train, cntr)

    # Train per-cluster stacking models
    train_start_time = time.time()
    models, cv_scores, base_models = train_models(features_pca_train, y_train, clusters_train)
    train_time = time.time() - train_start_time
    print(f"[INFO] Training took {train_time:.2f} seconds.")

    # Evaluate
    test_start_time = time.time()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / args.predictions_filename
    evaluate_models(X_test, y_test, models, cntr, pca, scaler_y, output_csv_path=str(predictions_path), error_threshold=args.error_threshold)
    test_time = time.time() - test_start_time
    print(f"[INFO] Testing took {test_time:.2f} seconds.")

if __name__ == "__main__":
    main()

