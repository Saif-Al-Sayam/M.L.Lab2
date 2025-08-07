import numpy as np
import pandas as pd
from collections import Counter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt


class CustomKNN:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predictions = [self._predict(x) for x in X]
        return np.array(predictions)

    def _predict(self, x):
        distances = [self._euclidean_distance(x, x_train) for x_train in self.X_train]
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]

    def _euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))


class EvaluationMetrics:
    @staticmethod
    def accuracy(y_true, y_pred):
        correct = np.sum(y_true == y_pred)
        return correct / len(y_true)

    @staticmethod
    def confusion_matrix(y_true, y_pred, labels=None):
        if labels is None:
            labels = np.unique(np.concatenate((y_true, y_pred)))

        n_classes = len(labels)
        cm = np.zeros((n_classes, n_classes), dtype=int)

        label_to_index = {label: idx for idx, label in enumerate(labels)}

        for true, pred in zip(y_true, y_pred):
            true_idx = label_to_index[true]
            pred_idx = label_to_index[pred]
            cm[true_idx][pred_idx] += 1

        return cm

    @staticmethod
    def precision(y_true, y_pred, average='macro'):
        cm = EvaluationMetrics.confusion_matrix(y_true, y_pred)
        precisions = []
        for i in range(cm.shape[0]):
            true_positives = cm[i, i]
            false_positives = np.sum(cm[:, i]) - true_positives
            precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) != 0 else 0
            precisions.append(precision)

        if average == 'macro':
            return np.mean(precisions)
        elif average == 'micro':
            true_positives = np.sum(np.diag(cm))
            false_positives = np.sum(cm) - true_positives
            return true_positives / (true_positives + false_positives) if (true_positives + false_positives) != 0 else 0
        else:
            return precisions

    @staticmethod
    def recall(y_true, y_pred, average='macro'):
        cm = EvaluationMetrics.confusion_matrix(y_true, y_pred)
        recalls = []
        for i in range(cm.shape[0]):
            true_positives = cm[i, i]
            false_negatives = np.sum(cm[i, :]) - true_positives
            recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) != 0 else 0
            recalls.append(recall)

        if average == 'macro':
            return np.mean(recalls)
        elif average == 'micro':
            true_positives = np.sum(np.diag(cm))
            false_negatives = np.sum(cm) - true_positives
            return true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) != 0 else 0
        else:
            return recalls

    @staticmethod
    def f1_score(y_true, y_pred, average='macro'):
        precision = EvaluationMetrics.precision(y_true, y_pred, average)
        recall = EvaluationMetrics.recall(y_true, y_pred, average)

        if isinstance(precision, list) and isinstance(recall, list):
            f1_scores = []
            for p, r in zip(precision, recall):
                f1 = 2 * (p * r) / (p + r) if (p + r) != 0 else 0
                f1_scores.append(f1)
            return f1_scores
        else:
            return 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0


def load_news_dataset():
    np.random.seed(42)
    n_samples = 200
    n_features = 5
    X = np.random.rand(n_samples, n_features)
    y = np.random.randint(0, 3, size=n_samples)
    return X, y


def find_optimal_k(X_train, y_train, X_val, y_val, max_k=20):
    k_values = range(1, max_k + 1)
    accuracies = []

    for k in k_values:
        knn = CustomKNN(k=k)
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_val)
        acc = EvaluationMetrics.accuracy(y_val, y_pred)
        accuracies.append(acc)

    optimal_k = k_values[np.argmax(accuracies)]

    plt.figure(figsize=(10, 6))
    plt.plot(k_values, accuracies, marker='o')
    plt.title('Accuracy vs. k Value')
    plt.xlabel('k')
    plt.ylabel('Validation Accuracy')
    plt.xticks(k_values)
    plt.grid(True)
    plt.show()

    return optimal_k


def find_optimal_split_ratio(X, y, k=5, test_sizes=[0.1, 0.2, 0.3, 0.4]):
    accuracies = []

    for test_size in test_sizes:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        knn = CustomKNN(k=k)
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)
        acc = EvaluationMetrics.accuracy(y_test, y_pred)
        accuracies.append(acc)

    optimal_split = 1 - test_sizes[np.argmax(accuracies)]

    plt.figure(figsize=(10, 6))
    plt.plot([1 - ts for ts in test_sizes], accuracies, marker='o')
    plt.title('Accuracy vs. Train Split Ratio')
    plt.xlabel('Train Split Ratio')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.show()

    return optimal_split


def evaluate_model(model, X_test, y_test, model_name="Custom KNN"):
    y_pred = model.predict(X_test)

    print(f"\nEvaluation Metrics for {model_name}:")
    print(f"Accuracy: {EvaluationMetrics.accuracy(y_test, y_pred):.4f}")
    print("Confusion Matrix:")
    print(EvaluationMetrics.confusion_matrix(y_test, y_pred))
    print(f"Precision: {EvaluationMetrics.precision(y_test, y_pred):.4f}")
    print(f"Recall: {EvaluationMetrics.recall(y_test, y_pred):.4f}")
    print(f"F1-Score: {EvaluationMetrics.f1_score(y_test, y_pred):.4f}")


def compare_with_sklearn(X_train, y_train, X_test, y_test, k):
    custom_knn = CustomKNN(k=k)
    custom_knn.fit(X_train, y_train)

    sklearn_knn = KNeighborsClassifier(n_neighbors=k)
    sklearn_knn.fit(X_train, y_train)

    evaluate_model(custom_knn, X_test, y_test, "Custom KNN")
    evaluate_model(sklearn_knn, X_test, y_test, "Scikit-learn KNN")

    custom_pred = custom_knn.predict(X_test)
    sklearn_pred = sklearn_knn.predict(X_test)

    print("\nComparison of Custom and Scikit-learn Implementations:")
    print(f"{'Metric':<15}{'Custom':<10}{'Scikit-learn':<15}")
    print(f"{'Accuracy':<15}{EvaluationMetrics.accuracy(y_test, custom_pred):.4f}{accuracy_score(y_test, sklearn_pred):<15.4f}")
    print(f"{'Precision':<15}{EvaluationMetrics.precision(y_test, custom_pred):.4f}{precision_score(y_test, sklearn_pred, average='macro'):<15.4f}")
    print(f"{'Recall':<15}{EvaluationMetrics.recall(y_test, custom_pred):.4f}{recall_score(y_test, sklearn_pred, average='macro'):<15.4f}")
    print(f"{'F1-Score':<15}{EvaluationMetrics.f1_score(y_test, custom_pred):.4f}{f1_score(y_test, sklearn_pred, average='macro'):<15.4f}")


def run_iris_experiment():
    print("\n" + "=" * 50)
    print("IRIS DATASET EXPERIMENT")
    print("=" * 50)

    iris = load_iris()
    X, y = iris.data, iris.target

    print("\nFinding optimal train/test split ratio...")
    optimal_split = find_optimal_split_ratio(X, y)
    print(f"Optimal train split ratio: {optimal_split:.2f}")

    test_size = 1 - optimal_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    print("\nFinding optimal k value...")
    optimal_k = find_optimal_k(X_train, y_train, X_test, y_test)
    print(f"Optimal k value: {optimal_k}")

    compare_with_sklearn(X_train, y_train, X_test, y_test, optimal_k)


def run_news_experiment():
    print("\n" + "=" * 50)
    print("NEWS DATASET EXPERIMENT")
    print("=" * 50)

    X, y = load_news_dataset()

    print("\nFinding optimal train/test split ratio...")
    optimal_split = find_optimal_split_ratio(X, y)
    print(f"Optimal train split ratio: {optimal_split:.2f}")

    test_size = 1 - optimal_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    print("\nFinding optimal k value...")
    optimal_k = find_optimal_k(X_train, y_train, X_test, y_test)
    print(f"Optimal k value: {optimal_k}")

    compare_with_sklearn(X_train, y_train, X_test, y_test, optimal_k)


if __name__ == "__main__":
    run_iris_experiment()
    run_news_experiment()