"""
Modellek Tanítása és Kiértékelése (ConvNet CNN vs. SGDClassifier).
A 8. laborban megismert Scikit-Learn módszerek (StandardScaler, SGDClassifier,
k-fold cross_val_score, confusion_matrix, precision_score, recall_score, joblib dump/load)
kiterjesztése 19 osztályos kézírás-felismerésre, és összehasonlítása egy PyTorch CNN-nel.
"""

import os
import sys
# A projekt gyökérkönyvtárának hozzáadása a python útvonalhoz
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import time
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import dump

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from app.models.architectures import ConvNet, CLASSES, NUM_CLASSES
from train.dataset import build_unified_dataset

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train_pytorch_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                        epochs: int = 6, lr: float = 0.001, model_name: str = "ConvNet (CNN)"):
    """PyTorch ConvNet (CNN) tanítási ciklusa."""
    print(f"\n--- {model_name} Tanítása ({DEVICE}) ---")
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        history['train_loss'].append(epoch_loss)

        # Validáció
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_acc = correct / total
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)

        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {epoch_loss:.4f} - Val Loss: {epoch_val_loss:.4f} - Val Acc: {epoch_val_acc * 100:.2f}%")

    train_duration = time.time() - start_time
    print(f"{model_name} betanítva {train_duration:.2f} másodperc alatt.")
    return model, history, train_duration


def evaluate_pytorch_model(model: nn.Module, test_loader: DataLoader):
    """PyTorch modell tesztelése: Accuracy, Precision, Recall, F1 és inferencia idő."""
    model.eval()
    all_preds = []
    all_labels = []
    start_time = time.time()

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    inference_time = (time.time() - start_time) / len(test_loader.dataset) * 1000.0
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    metrics = compute_classification_metrics(all_labels, all_preds)
    return metrics, all_preds, all_labels, inference_time


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    A 8. labor alapján: nem csak Accuracy-t mérünk, hanem Precision, Recall és F1 mutatókat is.
    Többosztályos (19 osztály) esetben macro átlagolást alkalmazunk.
    """
    return {
        'accuracy': round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        'precision': round(float(precision_score(y_true, y_pred, average='macro', zero_division=0)) * 100, 2),
        'recall': round(float(recall_score(y_true, y_pred, average='macro', zero_division=0)) * 100, 2),
        'f1_score': round(float(f1_score(y_true, y_pred, average='macro', zero_division=0)) * 100, 2),
    }


def main():
    os.makedirs('saved_models', exist_ok=True)
    os.makedirs('assets', exist_ok=True)

    # 1. Adathalmaz generálása és betöltése
    train_dataset, test_dataset, (train_x, train_y, test_x, test_y) = build_unified_dataset(
        samples_per_math_class=1200,
        mnist_max_samples=12000
    )

    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    results = {}

    # -------------------------------------------------------------
    # 2. MODELL 1: ConvNet (CNN - PyTorch)
    # -------------------------------------------------------------
    cnn_model = ConvNet(num_classes=NUM_CLASSES)
    cnn_model, cnn_history, cnn_train_time = train_pytorch_model(
        cnn_model, train_loader, test_loader, epochs=6, lr=0.001, model_name="ConvNet (CNN)"
    )
    cnn_m, cnn_preds, true_labels, cnn_inf_time = evaluate_pytorch_model(cnn_model, test_loader)
    torch.save(cnn_model.state_dict(), 'saved_models/cnn_model.pt')
    cnn_size_kb = os.path.getsize('saved_models/cnn_model.pt') / 1024

    results['ConvNet (CNN)'] = {
        **cnn_m,
        'train_time_sec': round(cnn_train_time, 2),
        'inference_time_ms': round(cnn_inf_time, 3),
        'size_kb': round(cnn_size_kb, 1)
    }

    # -------------------------------------------------------------
    # 3. MODELL 2: SGDClassifier + StandardScaler (Scikit-Learn, 8. labor alapján)
    # -------------------------------------------------------------
    print("\n--- SGDClassifier (+ StandardScaler) Tanítása ---")
    # 28x28 képek kilapítása 784 elemű vektorokká (ahogy a 8. laborban)
    sgd_train_x = train_x.reshape(len(train_x), -1)
    sgd_test_x = test_x.reshape(len(test_x), -1)

    # StandardScaler + SGDClassifier egyetlen sklearn Pipeline-ban
    # A loss='log_loss' engedélyezi a valószínűségbecslést (predict_proba) a webes UI-hoz
    sgd_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', SGDClassifier(loss='log_loss', max_iter=300, tol=1e-3, random_state=42, n_jobs=-1))
    ])

    # 3-szoros keresztvalidáció (k-fold cross validation a 8. labor alapján)
    print("3-fold Cross-Validation futtatása SGDClassifier-re...")
    cv_scores = cross_val_score(sgd_pipeline, sgd_train_x, train_y, cv=3, scoring='accuracy', n_jobs=-1)
    cv_mean = round(float(np.mean(cv_scores)) * 100, 2)
    print(f"SGD 3-fold CV eredmények: {[round(float(s) * 100, 2) for s in cv_scores]}% (Átlag: {cv_mean}%)")

    # Teljes tanítóhalmazon tanítás
    sgd_start = time.time()
    sgd_pipeline.fit(sgd_train_x, train_y)
    sgd_train_time = time.time() - sgd_start

    # Kiértékelés teszthalmazon
    sgd_inf_start = time.time()
    sgd_preds = sgd_pipeline.predict(sgd_test_x)
    sgd_inf_time = (time.time() - sgd_inf_start) / len(sgd_test_x) * 1000.0
    sgd_m = compute_classification_metrics(test_y, sgd_preds)

    # Mentés joblib.dump segítségével (a 8. labor alapján)
    dump(sgd_pipeline, 'saved_models/sgd_model.joblib')
    sgd_size_kb = os.path.getsize('saved_models/sgd_model.joblib') / 1024

    results['SGDClassifier (Scikit-Learn)'] = {
        **sgd_m,
        'cv_accuracy_3fold': cv_mean,
        'train_time_sec': round(sgd_train_time, 2),
        'inference_time_ms': round(sgd_inf_time, 3),
        'size_kb': round(sgd_size_kb, 1)
    }

    print("\n=== ÖSSZEHASONLÍTÓ EREDMÉNYEK ===")
    for name, m in results.items():
        print(
            f"{name:28} | Acc: {m['accuracy']}% | Prec: {m['precision']}% | "
            f"Rec: {m['recall']}% | F1: {m['f1_score']}% | "
            f"Tanítás: {m['train_time_sec']}s | Méret: {m['size_kb']} KB"
        )

    # Metrikák mentése JSON-be
    with open('saved_models/comparison_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    # -------------------------------------------------------------
    # 4. DIAGRAMOK ÉS KONFÚZIÓS MÁTRIXOK GENERÁLÁSA
    # -------------------------------------------------------------
    print("\nGrafikonok mentése az assets/ mappába...")

    # A) Összehasonlító diagram (Accuracy, Precision, Recall, F1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    model_names = ['ConvNet\n(CNN)', 'SGDClassifier\n(StandardScaler)']
    keys = list(results.keys())
    accuracies = [results[k]['accuracy'] for k in keys]
    precisions = [results[k]['precision'] for k in keys]
    recalls = [results[k]['recall'] for k in keys]
    inf_times = [results[k]['inference_time_ms'] for k in keys]

    x_pos = np.arange(len(model_names))
    width = 0.25
    axes[0].bar(x_pos - width, accuracies, width, label='Accuracy', color='#2563eb')
    axes[0].bar(x_pos, precisions, width, label='Precision', color='#10b981')
    axes[0].bar(x_pos + width, recalls, width, label='Recall', color='#f59e0b')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(model_names)
    axes[0].set_ylim(75, 102)
    axes[0].set_title('Osztályozási Metrikák (%)')
    axes[0].legend(loc='lower right')
    for i in range(len(keys)):
        axes[0].text(x_pos[i] - width, accuracies[i] + 0.5, f"{accuracies[i]}%", ha='center', fontsize=8, fontweight='bold')
        axes[0].text(x_pos[i], precisions[i] + 0.5, f"{precisions[i]}%", ha='center', fontsize=8)
        axes[0].text(x_pos[i] + width, recalls[i] + 0.5, f"{recalls[i]}%", ha='center', fontsize=8)

    train_times = [results[k]['train_time_sec'] for k in keys]
    axes[1].bar(model_names, train_times, color=['#2563eb', '#f59e0b'])
    axes[1].set_title('Tanítási Idő (másodperc)')
    for i, v in enumerate(train_times):
        axes[1].text(i, v + 0.5, f"{v}s", ha='center', fontweight='bold')

    axes[2].bar(model_names, inf_times, color=['#2563eb', '#f59e0b'])
    axes[2].set_title('Inferencia Késleltetés (ms / minta)')
    for i, v in enumerate(inf_times):
        axes[2].text(i, v + 0.002, f"{v}ms", ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig('assets/model_comparison.png', dpi=200)
    plt.close()

    # B) CNN Konfúziós Mátrix
    cm_cnn = confusion_matrix(true_labels, cnn_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_cnn, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('ConvNet (CNN) Konfúziós Mátrix - 19 Osztály')
    plt.xlabel('Predikált Osztály')
    plt.ylabel('Valós Osztály')
    plt.tight_layout()
    plt.savefig('assets/confusion_matrix_cnn.png', dpi=200)
    plt.close()

    # C) SGDClassifier Konfúziós Mátrix (összehasonlításhoz a 8. labor mintájára)
    cm_sgd = confusion_matrix(test_y, sgd_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_sgd, annot=True, fmt='d', cmap='Oranges',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('SGDClassifier (+ StandardScaler) Konfúziós Mátrix - 19 Osztály')
    plt.xlabel('Predikált Osztály')
    plt.ylabel('Valós Osztály')
    plt.tight_layout()
    plt.savefig('assets/confusion_matrix_sgd.png', dpi=200)
    plt.close()

    # D) CNN Tanulási görbék (Loss & Accuracy)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(cnn_history['train_loss'], label='CNN Train Loss', color='#2563eb', linewidth=2)
    plt.plot(cnn_history['val_loss'], label='CNN Val Loss', color='#3b82f6', linestyle='--')
    plt.title('ConvNet Veszteség (Loss) az Epochok során')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot([a * 100 for a in cnn_history['val_acc']], label='CNN Val Pontosság', color='#2563eb', linewidth=2)
    plt.axhline(y=sgd_m['accuracy'], color='#f59e0b', linestyle='--', linewidth=2,
                label=f"SGDClassifier Baseline ({sgd_m['accuracy']}%)")
    plt.title('Validációs Pontosság (%) vs. SGDClassifier Baseline')
    plt.xlabel('Epoch')
    plt.ylabel('Pontosság (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('assets/learning_curves.png', dpi=200)
    plt.close()

    print("Tanítás és értékelés sikeresen befejeződött!")


if __name__ == '__main__':
    main()
