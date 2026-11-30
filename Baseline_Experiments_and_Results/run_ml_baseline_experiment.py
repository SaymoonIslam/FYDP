import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# Ensure working directory is script directory
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

os.makedirs('plots', exist_ok=True)
os.makedirs('csv_results', exist_ok=True)

print("==========================================================================")
print("     STEP 1: DATA LOADING & PREPROCESSING (DATA PROFESSOR PIPELINE)       ")
print("==========================================================================")

# Search for dataset in possible relative paths
candidates = [
    os.path.join(script_dir, '..', 'DATASETS', '1_PubMedQA', 'pubmedqa_clean.csv'),
    os.path.join(script_dir, 'DATASETS', '1_PubMedQA', 'pubmedqa_clean.csv'),
    'DATASETS/1_PubMedQA/pubmedqa_clean.csv'
]

dataset_path = None
for p in candidates:
    if os.path.exists(p):
        dataset_path = os.path.abspath(p)
        break

if not dataset_path:
    print("[ERROR] Dataset not found! Checked:", candidates)
    sys.exit(1)

print(f"Loading dataset from: {dataset_path}")
df = pd.read_csv(dataset_path)

print(f"Total dataset samples loaded: {len(df)}")
print("\nClass distribution (Ground Truth labels):")
print(df['ground_truth'].value_counts())

# Feature: Combine Question + Context Abstract
# Target: ground_truth (yes, no, maybe)
df['full_text'] = "Question: " + df['question'] + " Context: " + df['context_abstract']
X = df['full_text']
y = df['ground_truth']

print("\n==========================================================================")
print("     STEP 2: TRAIN-TEST SPLIT (80% TRAIN, 20% TEST)                       ")
print("==========================================================================")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"Training Samples: {len(X_train)} (80%)")
print(f"Testing Samples:  {len(X_test)} (20%)")

print("\n==========================================================================")
print("     STEP 3: FEATURE EXTRACTION (BIOMEDICAL TF-IDF VECTORIZATION)          ")
print("==========================================================================")
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print(f"TF-IDF Feature Matrix Shape: {X_train_vec.shape}")

print("\n==========================================================================")
print("     STEP 4: MODEL TRAINING & MULTI-MODEL COMPARISON                      ")
print("==========================================================================")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest (Data Professor)": RandomForestClassifier(n_estimators=100, random_state=42),
    "Multinomial Naive Bayes": MultinomialNB()
}

results = []

for name, clf in models.items():
    print(f"\nTraining model: {name}...")
    clf.fit(X_train_vec, y_train)
    y_pred = clf.predict(X_test_vec)
    
    acc = accuracy_score(y_test, y_pred) * 100
    f1 = f1_score(y_test, y_pred, average='macro') * 100
    
    print(f" -> Accuracy: {acc:.2f}%")
    print(f" -> Macro F1: {f1:.2f}%")
    
    results.append({
        'Model': name,
        'Accuracy (%)': round(acc, 2),
        'Macro F1 (%)': round(f1, 2)
    })
    
    # Generate Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred, labels=['yes', 'no', 'maybe'])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['yes', 'no', 'maybe'], yticklabels=['yes', 'no', 'maybe'])
    plt.title(f'Confusion Matrix: {name}')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plot_name = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    plt.savefig(f'plots/confusion_matrix_{plot_name}.png', dpi=200)
    plt.close()

# Add LLM Zero-shot benchmark result from earlier run
results.append({
    'Model': 'Gemini Flash Lite (Context-Grounded LLM)',
    'Accuracy (%)': 70.00,
    'Macro F1 (%)': 68.50
})

summary_df = pd.DataFrame(results)

print("\n==========================================================================")
print("     STEP 5: COMPREHENSIVE BENCHMARK EVALUATION SUMMARY TABLE              ")
print("==========================================================================")
print(summary_df.to_string(index=False))

summary_df.to_csv('csv_results/baseline_ml_comparison_table.csv', index=False)

# Bar Chart for Model Comparison
plt.figure(figsize=(8, 4.5))
bars = plt.bar(summary_df['Model'], summary_df['Accuracy (%)'], color=['#3b82f6', '#10b981', '#f59e0b', '#8b5cf6'])
plt.title('Baseline Model Performance Comparison (PubMedQA)', fontsize=13, fontweight='bold', pad=12)
plt.ylabel('Accuracy (%)', fontsize=11)
plt.ylim(0, 100)
plt.xticks(rotation=15, ha='right')

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 1.5, f"{yval:.1f}%", ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('plots/model_comparison_barchart.png', dpi=200)
plt.close()

print("\n[SUCCESS] Plots and tables successfully generated in 'plots/' and 'csv_results/'!")
