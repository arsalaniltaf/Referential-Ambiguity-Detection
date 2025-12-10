Weighted Referential Ambiguity Detector
Author: Muhammad Arsalan

This project implements a weighted hybrid machine learning pipeline for detecting
REFERENTIAL AMBIGUITY in natural-language software requirements. The system
combines TF-IDF textual features, handcrafted linguistic/numeric features,
feature weighting, a RandomForest classifier, probability calibration, and
threshold optimization to maximize the F1-score.

============================================================
1. PROJECT FEATURES
============================================================
- Interactive dataset loading (user enters CSV file path)
- Word-level TF-IDF (1–4 grams)
- Character-level TF-IDF (3–6 character n-grams)
- Binary presence features for pronouns/demonstratives (“this”, “that”, “it”, “they”)
- Handcrafted numeric features:
    * requirement length
    * number of words
    * sentence count
    * pronouns
    * demonstratives
    * possessive indicators
    * passive voice indicators
    * modals
    * conjunctions
    * coreference ratio
    * long sentence indicator
    * ambiguous “this” usage
    * long word count
    * average word length
- Feature weighting:
    * Textual TF-IDF features: 60%
    * Numeric engineered features: 40%
- RandomForestClassifier with balanced class weights
- Probability calibration using CalibratedClassifierCV (sigmoid)
- Threshold optimization based on precision–recall F1 maximization
- Automatic saving of:
    * trained model
    * calibrated model
    * evaluation metrics
    * summary predictions
    * evaluation chart

============================================================
2. FILE STRUCTURE
============================================================
project_folder/
│
├── referential_ambiguity_detector.py     (main script)
├── dataset.csv (or other CSV)            (script will prompt for this path)
└── results/                              (created automatically when saving output)

============================================================
3. INSTALLATION REQUIREMENTS
============================================================
Python 3.8 or above recommended.

Required packages:
    pandas
    numpy
    scikit-learn
    joblib
    matplotlib
    seaborn

Install with:
    pip install pandas numpy scikit-learn joblib matplotlib seaborn

============================================================
4. HOW THE PIPELINE WORKS
============================================================

(1) DATA LOADING
    - Script prompts for dataset CSV path.
    - Automatically detects text column (req, text, content).
    - Detects label column (ref, label, target).
    - Cleans and normalizes data, handles missing values.

(2) FEATURE ENGINEERING
    - Sparse text features:
        * Word TF-IDF (1–4 grams)
        * Char TF-IDF (3–6 grams)
        * Binary presence feature for target pronouns/demonstratives
    - Dense numeric linguistic features extracted by EnhancedFeatureExtractor.
    - Numeric features are scaled using StandardScaler.

(3) FEATURE WEIGHTING
    - scale_text_features(X) multiplies textual features by 0.6
    - scale_numeric_features(X) multiplies numeric features by 0.4
    - Achieves balanced influence between textual and numeric features.

(4) MODEL TRAINING
    - RandomForestClassifier with:
        * n_estimators=400
        * max_depth=12
        * min_samples_leaf=2
        * class_weight='balanced_subsample'
    - The model is trained on training split.

(5) EVALUATION & CALIBRATION
    - Standard report: precision, recall, F1-score.
    - Calibration with CalibratedClassifierCV.
    - Optimal threshold selected using precision–recall F1 maximization.
    - Summary CSV and evaluation chart generated.

(6) SAVING OUTPUT
    Output directory (default: ./results) will contain:
        - weighted_model.joblib
        - calibrated_model.joblib
        - results.json
        - summary.csv
        - evaluation_chart.png

============================================================
5. USAGE INSTRUCTIONS
============================================================

MACOS:
    1. Open Terminal.
    2. Navigate to project folder:
           cd /path/to/project_folder
    3. Run:
           python3 referential_ambiguity_detector.py
    4. Follow prompts:
           - Enter dataset CSV path
           - Enter save directory (or press Enter for default ./results)

WINDOWS:
    1. Open Command Prompt or PowerShell.
    2. Navigate to project folder:
           cd C:\path\to\project_folder
    3. Run:
           python referential_ambiguity_detector.py
    4. Follow prompts as above.

============================================================
6. EXPECTED DATASET FORMAT
============================================================
Your CSV must contain:
    - A text column (names: Requirement)
    - A binary label column (names: Referential)
    - Label should be 0 or 1

If your dataset is named differently, rename columns or modify the loader logic.

============================================================
7. OUTPUT FILES EXPLAINED
============================================================
weighted_model.joblib         → trained RandomForest pipeline  
calibrated_model.joblib       → probability-calibrated model  
results.json                  → optimized classification metrics  
summary.csv                   → predictions + probabilities  
evaluation_chart.png          → precision/recall/F1 bar chart  

============================================================
8. DATASET REFERENCE (ZENODO)
============================================================
https://github.com/mervekantarci/ReqEvalTask2/tree/main

============================================================
9. NOTES & TIPS
============================================================
- Ensure labels are integers (0 or 1).
- Large TF-IDF matrices may require substantial memory.
- Modify scale_text_features() and scale_numeric_features() to rebalance feature influence.
- Adjust TF-IDF max_features for performance or accuracy.
- Set random seeds for full reproducibility.

============================================================
10. CONTACT
============================================================
For questions or improvements, contact the author or open a GitHub issue.

