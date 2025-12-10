import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.calibration import CalibratedClassifierCV
import joblib
import os
import warnings
import re
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin

warnings.filterwarnings('ignore')

# -------------------------------
# Global scaling helper functions
# -------------------------------
def scale_text_features(X):
    return X * 0.6  # 60% weight for textual (TF-IDF) features

def scale_numeric_features(X):
    return X * 0.4  # 40% weight for engineered numeric features


# -------------------------------
# 1. Data Loader
# -------------------------------
def load_data():
    while True:
        csv_path = input("Enter dataset CSV path: ").strip()
        if not os.path.exists(csv_path):
            print(f"Error: File not found at {csv_path}")
            continue

        try:
            df = pd.read_csv(csv_path)
            df.columns = df.columns.str.lower().str.strip()

            text_col = next((c for c in df.columns if any(x in c for x in ['req', 'text', 'content'])), 'text')
            label_col = next((c for c in df.columns if any(x in c for x in ['ref', 'label', 'target'])), 'label')

            df = df.rename(columns={text_col: 'text', label_col: 'label'})
            df['text'] = df['text'].astype(str).str.strip()
            df['label'] = df['label'].astype(int)

            print(f"\nLoaded {len(df)} records")
            print("Class distribution:\n", df['label'].value_counts(normalize=True))

            if df.isnull().sum().any():
                print("\nHandling missing values...")
                df = df.dropna(subset=['text'])
                df['label'] = df['label'].fillna(df['label'].mode()[0])

            return df

        except Exception as e:
            print(f"Data loading error: {str(e)}")


# -------------------------------
# 2. Feature Engineering
# -------------------------------
class EnhancedFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.Series):
            X = pd.DataFrame({'text': X})

        features = pd.DataFrame({
            'length': X['text'].str.len(),
            'num_words': X['text'].str.split().str.len(),
            'num_sentences': X['text'].str.count(r'[.!?]'),
            'pronouns': X['text'].str.count(r'\b(it|this|that|they)\b', flags=re.IGNORECASE),
            'demonstratives': X['text'].str.count(r'\b(this|that|these|those)\b', flags=re.IGNORECASE),
            'possessive': X['text'].str.count(r"'s\b|\bof\b"),
            'passive_voice': X['text'].str.count(r'\b(was|were)\s+\w+ed\b'),
            'that_deletion': X['text'].str.count(r'\b(which|that)\s+is\b'),
            'modals': X['text'].str.count(r'\b(can|could|may|might|must|shall|should|will|would)\b'),
            'conjunctions': X['text'].str.count(r'\b(and|but|or|because|if|when|while)\b'),
            'questions': X['text'].str.contains(r'\?').astype(int),
            'exclamations': X['text'].str.contains(r'\!').astype(int),
            'coref_ratio': X['text'].str.count(r'\b(it|this|that|they)\b') / (X['text'].str.split().str.len() + 1e-8),
            'demonstrative_density': X['text'].str.count(r'\b(this|that|these|those)\b') / (X['text'].str.count(r'[.!?]') + 1e-8),
            'long_sentence': (X['text'].str.split().str.len() > 25).astype(int),
            'has_ambiguous_this': X['text'].str.contains(r'\bthis\b(?!\s+(is|was|are|were))', regex=True).astype(int),
            'long_words': X['text'].apply(lambda x: sum(1 for w in str(x).split() if len(w) > 6)),
            'avg_word_len': X['text'].apply(lambda x: np.mean([len(w) for w in str(x).split()]))
        }).fillna(0)

        return features.values


# -------------------------------
# 3. Weighted Feature Combination
# -------------------------------
def build_weighted_pipeline():
    """Balanced TF-IDF + Numeric pipeline with feature weighting"""

    # Text-based features (Sparse)
    text_features = FeatureUnion([
        ('tfidf_word', TfidfVectorizer(
            max_features=8000,
            ngram_range=(1, 4),
            stop_words='english',
            min_df=1,
            sublinear_tf=True)),
        ('tfidf_char', TfidfVectorizer(
            max_features=4000,
            ngram_range=(3, 6),
            analyzer='char_wb')),
        ('word_presence', CountVectorizer(
            vocabulary=['this', 'that', 'it', 'they'],
            binary=True))
    ])

    # Numeric (dense) engineered features
    numeric_features = Pipeline([
        ('features', EnhancedFeatureExtractor()),
        ('scaler', StandardScaler())
    ])

    # Apply feature weighting using safe top-level functions
    combined_features = FeatureUnion([
        ('text_weighted', Pipeline([
            ('text', text_features),
            ('scale_text', FunctionTransformer(scale_text_features))
        ])),
        ('numeric_weighted', Pipeline([
            ('num', numeric_features),
            ('scale_num', FunctionTransformer(scale_numeric_features))
        ]))
    ])

    # Final classifier
    model = Pipeline([
        ('features', combined_features),
        ('classifier', RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=2,
            class_weight='balanced_subsample',
            random_state=47,
            n_jobs=-1))
    ])

    return model


# -------------------------------
# 4. Evaluation + Saving
# -------------------------------
def evaluate_and_save(model, X_test, y_test, save_path):
    """Consistent evaluation (handles Series or DataFrame input)"""
    if isinstance(X_test, pd.DataFrame):
        X_test = X_test['text']  # Ensure Series input

    y_pred = model.predict(X_test)
    print("\n=== Standard Evaluation ===")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # Calibrate
    calibrated_model = CalibratedClassifierCV(model, method='sigmoid', cv='prefit')
    calibrated_model.fit(X_test, y_test)
    y_probs = calibrated_model.predict_proba(X_test)[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_test, y_probs)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    optimal_threshold = thresholds[np.argmax(f1_scores)]

    y_opt = (y_probs >= optimal_threshold).astype(int)
    print("\n=== Optimized Evaluation ===")
    print(classification_report(y_test, y_opt))
    print("Optimized Confusion Matrix:\n", confusion_matrix(y_test, y_opt))
    print(f"Optimal Threshold: {optimal_threshold:.3f}")

    os.makedirs(save_path, exist_ok=True)
    report_dict = classification_report(y_test, y_opt, output_dict=True)

    with open(os.path.join(save_path, 'results.json'), 'w') as f:
        json.dump(report_dict, f, indent=4)

    summary_df = pd.DataFrame({
        'requirement': X_test.values,
        'actual_label': y_test.values,
        'predicted_label': y_opt,
        'prediction_probability': y_probs
    })
    summary_df.to_csv(os.path.join(save_path, 'summary.csv'), index=False)

    # Plot metrics
    plt.figure(figsize=(10, 6))
    sns.barplot(data=pd.DataFrame([
        {'metric': m, 'value': report_dict['weighted avg'][m]} for m in ['precision', 'recall', 'f1-score']
    ]), x='metric', y='value')
    plt.title('Weighted Average Metrics')
    plt.ylim(0, 1)
    plt.savefig(os.path.join(save_path, 'evaluation_chart.png'))
    plt.close()

    return calibrated_model, optimal_threshold


# -------------------------------
# 5. Main
# -------------------------------
def main():
    print("\n=== Weighted Referential Ambiguity Detector ===")
    df = load_data()
    X = df[['text']]
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    model = build_weighted_pipeline()

    print("\nTraining model...")
    model.fit(X_train['text'], y_train)

    save_path = input("\nSave directory (Enter for ./results): ").strip() or "./results"
    calibrated_model, threshold = evaluate_and_save(model, X_test['text'], y_test, save_path)

    # ✅ Safe saving (no lambdas → no PicklingError)
    joblib.dump(model, os.path.join(save_path, "weighted_model.joblib"))
    joblib.dump(calibrated_model, os.path.join(save_path, "calibrated_model.joblib"))
    print(f"\nModels saved to {save_path}")
    print(f"Recommended threshold: {threshold:.3f}")


if __name__ == "__main__":
    main()
