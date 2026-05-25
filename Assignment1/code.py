import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, f1_score,
                             precision_score, recall_score, classification_report)

import warnings
warnings.filterwarnings('ignore')
# Step 1: Load Data
df = pd.read_csv(r'C:\Users\Kurdi\Desktop\Coding Projects\ENSE461-AppliedAI\Assignment1\cwstep.csv')
df.columns = ['Coldwater_Valve', 'Steam_Valve', 'Level', 'Temperature', 'CW_Flow', 'Fault_Label']

print("Dataset Shape:", df.shape)
print("\nColumn Names:", df.columns.tolist())
print("\nMissing Values:\n", df.isnull().sum())
print("\nStatistical Summary:\n", df.describe())
print("\nClass Distribution:")
print(f"  Normal (0): {(df['Fault_Label']==0).sum()}")
print(f"  Faulty (1): {(df['Fault_Label']==1).sum()}")

# Figure 1: Class Distribution
fig, ax = plt.subplots(figsize=(6, 4))
counts = df['Fault_Label'].value_counts().sort_index()
bars = ax.bar(['Normal (0)', 'Faulty (1)'], counts.values,
              color=['#2ecc71', '#e74c3c'], edgecolor='black')
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 15,
            str(val), ha='center', va='bottom', fontweight='bold')
ax.set_xlabel('Operating Condition')
ax.set_ylabel('Number of Samples')
ax.set_title('Figure 1: Class Distribution in CSTR Dataset')
plt.tight_layout()
plt.savefig('fig1_class_distribution.png')
plt.show()

# Figure 2: Feature Distributions by Class
features = ['Coldwater_Valve', 'Steam_Valve', 'Level', 'Temperature', 'CW_Flow']
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()
for i, feat in enumerate(features):
    for label, color in zip([0, 1], ['#2ecc71', '#e74c3c']):
        subset = df[df['Fault_Label'] == label][feat]
        axes[i].hist(subset, bins=30, alpha=0.6, color=color,
                     label=f'{"Normal" if label==0 else "Faulty"}',
                     edgecolor='black', linewidth=0.5)
    axes[i].set_title(feat.replace('_', ' '))
    axes[i].set_xlabel('Value')
    axes[i].set_ylabel('Frequency')
    axes[i].legend(fontsize=8)
axes[5].axis('off')
fig.suptitle('Figure 2: Feature Distributions by Operating Condition', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('fig2_feature_distributions.png')
plt.show()

# Figure 3: Correlation Heatmap
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='RdBu_r', center=0, fmt='.3f',
            ax=ax, linewidths=0.5, square=True)
ax.set_title('Figure 3: Correlation Matrix')
plt.tight_layout()
plt.savefig('fig3_correlation_matrix.png')
plt.show()

# Step 2: Preprocess
X = df[['Coldwater_Valve', 'Steam_Valve', 'Level', 'Temperature', 'CW_Flow']].values
y = df['Fault_Label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Testing set:  {X_test.shape[0]} samples")

# Step 3: Define Neural Network using Scikit-Learn
model = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),  # 3 hidden layers
    activation='relu',                  # ReLU activation for hidden layers
    solver='adam',                      # Adam optimizer
    learning_rate_init=0.001,           # Learning rate
    max_iter=500,                       # Max epochs
    batch_size=16,                      # Mini-batch size
    alpha=0.0001,                       # L2 regularization
    early_stopping=True,                # Prevent overfitting
    validation_fraction=0.15,           # 15% validation split
    n_iter_no_change=30,                # Early stopping patience
    random_state=42
)

print("\nNeural Network Architecture:")
print("  Input Layer:    5 neurons (5 process variables)")
print("  Hidden Layer 1: 128 neurons, ReLU")
print("  Hidden Layer 2: 64 neurons, ReLU")
print("  Hidden Layer 3: 32 neurons, ReLU")
print("  Output Layer:   Logistic (Sigmoid)")

# Step 4: Train the Model
model.fit(X_train, y_train)

print(f"\nTraining completed in {model.n_iter_} epochs")
print(f"Final loss: {model.loss_:.6f}")
print(f"Best validation score: {model.best_validation_score_:.4f}")

# Figure 5: Training Curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.plot(model.loss_curve_, 'b-', linewidth=1.5)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training Loss')
ax1.grid(True, alpha=0.3)

ax2.plot(model.validation_scores_, 'r-', linewidth=1.5)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.set_title('Validation Accuracy')
ax2.grid(True, alpha=0.3)

fig.suptitle('Figure 5: Model Learning Performance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('fig5_training_curves.png')
plt.show()

# Figure 6: Combined Training Curve
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(model.loss_curve_, 'b-', linewidth=1.5, label='Training Loss')
ax2 = ax.twinx()
ax2.plot(model.validation_scores_, 'r-', linewidth=1.5, label='Validation Accuracy')
ax2.set_ylabel('Validation Accuracy', color='red')
ax2.tick_params(axis='y', labelcolor='red')
ax.set_xlabel('Epoch')
ax.set_ylabel('Training Loss', color='blue')
ax.tick_params(axis='y', labelcolor='blue')
ax.set_title('Figure 6: Training Loss and Validation Accuracy')
ax.grid(True, alpha=0.3)
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='center right')
plt.tight_layout()
plt.savefig('fig6_learning_performance.png')
plt.show()

# Step 5: Evaluate the Model
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

y_train_pred = model.predict(X_train)
train_acc = accuracy_score(y_train, y_train_pred)

# Step 6: Print Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

conf_matrix = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = conf_matrix.ravel()

print(f"\nTraining Accuracy: {train_acc:.4f}")
print(f"\nTest Accuracy:  {accuracy:.4f}")
print(f"Test Precision: {precision:.4f}")
print(f"Test Recall:    {recall:.4f}")
print(f"Test F1 Score:  {f1:.4f}")

print("\nConfusion Matrix:")
print(conf_matrix)
print(f"  TN={tn}, FP={fp}, FN={fn}, TP={tp}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Normal (0)', 'Faulty (1)']))

# Figure 7: Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Normal (0)', 'Faulty (1)'],
            yticklabels=['Normal (0)', 'Faulty (1)'],
            annot_kws={'size': 16, 'fontweight': 'bold'},
            linewidths=1, linecolor='black')
ax.set_xlabel('Predicted Label', fontsize=12)
ax.set_ylabel('True Label', fontsize=12)
ax.set_title('Figure 7: Confusion Matrix')
plt.tight_layout()
plt.savefig('fig7_confusion_matrix.png')
plt.show()

# Figure 8: Metrics Bar Chart
fig, ax = plt.subplots(figsize=(8, 5))
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
metrics_vals = [accuracy, precision, recall, f1]
bars = ax.bar(metrics_names, metrics_vals,
              color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'],
              edgecolor='black', width=0.6)
for bar, val in zip(bars, metrics_vals):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
            f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
ax.set_ylim(0, 1.1)
ax.set_ylabel('Score')
ax.set_title('Figure 8: Classification Performance Metrics')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('fig8_metrics_bar.png')
plt.show()

# Figure 9: Prediction Probability Distribution
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(y_pred_proba[y_test == 0], bins=30, alpha=0.6, color='#2ecc71',
        label='Normal', edgecolor='black', linewidth=0.5)
ax.hist(y_pred_proba[y_test == 1], bins=30, alpha=0.6, color='#e74c3c',
        label='Faulty', edgecolor='black', linewidth=0.5)
ax.axvline(x=0.5, color='black', linestyle='--', linewidth=1.5, label='Threshold')
ax.set_xlabel('Predicted Probability of Fault')
ax.set_ylabel('Frequency')
ax.set_title('Figure 9: Predicted Probability Distribution')
ax.legend()
plt.tight_layout()
plt.savefig('fig9_prediction_distribution.png')
plt.show()

print("\nAll figures saved.")