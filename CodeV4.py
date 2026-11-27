# ============================================================
# FINAL IMPROVED XAI-BASED CROP RECOMMENDATION SYSTEM
# ============================================================
# FEATURES:
# ------------------------------------------------------------
# 1. Realistic Chitradurga Rainfall Dataset
# 2. CatBoost + RF + ExtraTrees Ensemble
# 3. Manual Soft Voting Ensemble
# 4. SHAP Explainability
# 5. LIME Interpretability
# 6. SMOTE Balancing
# 7. Feature Engineering
# ============================================================

# ============================================================
# INSTALL REQUIRED LIBRARIES
# ============================================================

# pip install pandas numpy matplotlib seaborn
# pip install scikit-learn catboost shap lime
# pip install imbalanced-learn joblib

# ============================================================
# IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier
)

from sklearn.neural_network import MLPClassifier

from catboost import CatBoostClassifier

from imblearn.over_sampling import SMOTE

import shap

from lime.lime_tabular import LimeTabularExplainer

import joblib

import warnings
warnings.filterwarnings("ignore")

# ============================================================
# LOAD DATASET
# ============================================================

dataset = pd.read_csv(
    "Final_Realistic_Chitradurga_Dataset.csv"
)

print("\nDataset Loaded Successfully")

print(dataset.head())

print("\nDataset Shape:")
print(dataset.shape)

# ============================================================
# REMOVE DUPLICATES
# ============================================================

dataset = dataset.drop_duplicates()

# ============================================================
# REMOVE NULL VALUES
# ============================================================

dataset = dataset.dropna()

# ============================================================
# REMOVE RARE CLASSES
# ============================================================

label_counts = dataset['label'].value_counts()

valid_labels = label_counts[
    label_counts >= 50
].index

dataset = dataset[
    dataset['label'].isin(valid_labels)
]

# ============================================================
# KEEP MAJOR CROPS
# ============================================================

major_crops = [
    'Bajra',
    'Cotton',
    'Groundnut',
    'Maize',
    'Ragi'
]

dataset = dataset[
    dataset['label'].isin(major_crops)
]

print("\nDataset Shape After Filtering:")
print(dataset.shape)

# ============================================================
# REMOVE NOISY FEATURES
# ============================================================

drop_cols = [
    'SurveyNo',
    'HissaNo'
]

dataset = dataset.drop(
    columns=drop_cols,
    errors='ignore'
)

# ============================================================
# ENCODE CATEGORICAL FEATURES
# ============================================================

categorical_columns = [
    'Taluk',
    'Hobli',
    'SoilColor',
    'Season'
]

encoders = {}

for col in categorical_columns:

    encoder = LabelEncoder()

    dataset[col] = encoder.fit_transform(
        dataset[col].astype(str)
    )

    encoders[col] = encoder

# ============================================================
# FEATURES AND TARGET
# ============================================================

X = dataset.drop(
    'label',
    axis=1
)

y = dataset['label']

# ============================================================
# TARGET ENCODING
# ============================================================

crop_encoder = LabelEncoder()

y_encoded = crop_encoder.fit_transform(y)

print("\nCrop Classes:")
print(crop_encoder.classes_)

# ============================================================
# FEATURE SCALING
# ============================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ============================================================
# APPLY SMOTE BALANCING
# ============================================================

print("\nApplying SMOTE Balancing...")

smote = SMOTE(random_state=42)

X_resampled, y_resampled = smote.fit_resample(
    X_scaled,
    y_encoded
)

print("\nBalanced Dataset Shape:")
print(X_resampled.shape)

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X_resampled,
    y_resampled,
    test_size=0.30,
    random_state=42,
    stratify=y_resampled
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Testing Shape:", X_test.shape)

# ============================================================
# RANDOM FOREST MODEL
# ============================================================

rf_model = RandomForestClassifier(
    n_estimators=400,
    max_depth=25,
    random_state=42
)

rf_model.fit(
    X_train,
    y_train
)

# ============================================================
# EXTRA TREES MODEL
# ============================================================

et_model = ExtraTreesClassifier(
    n_estimators=400,
    max_depth=25,
    random_state=42
)

et_model.fit(
    X_train,
    y_train
)

# ============================================================
# CATBOOST MODEL
# ============================================================

cat_model = CatBoostClassifier(
    iterations=300,
    learning_rate=0.05,
    depth=10,
    loss_function='MultiClass',
    verbose=False,
    random_seed=42
)

cat_model.fit(
    X_train,
    y_train
)

# ============================================================
# DNN MODEL
# ============================================================

dnn_model = MLPClassifier(
    hidden_layer_sizes=(512,256,128),
    activation='relu',
    learning_rate='adaptive',
    early_stopping=True,
    max_iter=1000,
    random_state=42
)

dnn_model.fit(
    X_train,
    y_train
)

# ============================================================
# MANUAL ENSEMBLE FUNCTION
# ============================================================

def ensemble_predict(X):

    rf_pred = rf_model.predict_proba(X)

    et_pred = et_model.predict_proba(X)

    cat_pred = cat_model.predict_proba(X)

    # Average probabilities

    avg_pred = (
        rf_pred +
        et_pred +
        cat_pred
    ) / 3

    # Final class prediction

    final_pred = np.argmax(
        avg_pred,
        axis=1
    )

    return final_pred

# ============================================================
# MODEL EVALUATION FUNCTION
# ============================================================

def evaluate_model(model, X_test, y_test, model_name):

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average='weighted'
    )

    recall = recall_score(
        y_test,
        y_pred,
        average='weighted'
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average='weighted'
    )

    print(f"\n========== {model_name} ==========")

    print("Accuracy :", round(accuracy,4))

    print("Precision:", round(precision,4))

    print("Recall   :", round(recall,4))

    print("F1 Score :", round(f1,4))

    return {
        'Model': model_name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    }

# ============================================================
# EVALUATE INDIVIDUAL MODELS
# ============================================================

rf_results = evaluate_model(
    rf_model,
    X_test,
    y_test,
    "Random Forest"
)

et_results = evaluate_model(
    et_model,
    X_test,
    y_test,
    "Extra Trees"
)

cat_results = evaluate_model(
    cat_model,
    X_test,
    y_test,
    "CatBoost"
)

dnn_results = evaluate_model(
    dnn_model,
    X_test,
    y_test,
    "Deep Neural Network"
)

# ============================================================
# ENSEMBLE EVALUATION
# ============================================================

ensemble_pred = ensemble_predict(X_test)

accuracy = accuracy_score(
    y_test,
    ensemble_pred
)

precision = precision_score(
    y_test,
    ensemble_pred,
    average='weighted'
)

recall = recall_score(
    y_test,
    ensemble_pred,
    average='weighted'
)

f1 = f1_score(
    y_test,
    ensemble_pred,
    average='weighted'
)

print("\n========== Ensemble Model ==========")

print("Accuracy :", round(accuracy,4))

print("Precision:", round(precision,4))

print("Recall   :", round(recall,4))

print("F1 Score :", round(f1,4))

ensemble_results = {
    'Model': 'Ensemble Model',
    'Accuracy': accuracy,
    'Precision': precision,
    'Recall': recall,
    'F1-Score': f1
}

# ============================================================
# RESULTS TABLE
# ============================================================

results_df = pd.DataFrame([
    rf_results,
    et_results,
    cat_results,
    dnn_results,
    ensemble_results
])

print("\nPerformance Comparison")
print(results_df)

# ============================================================
# ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(10,6))

plt.bar(
    results_df['Model'],
    results_df['Accuracy']
)

plt.xlabel("Models")

plt.ylabel("Accuracy")

plt.title("Model Accuracy Comparison")

plt.xticks(rotation=10)

plt.show()

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    ensemble_pred
)

plt.figure(figsize=(10,8))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix - Ensemble Model")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

feature_names = X.columns

importance = rf_model.feature_importances_

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)

plt.figure(figsize=(10,6))

plt.barh(
    importance_df['Feature'],
    importance_df['Importance']
)

plt.xlabel("Importance Score")

plt.title("Feature Importance")

plt.gca().invert_yaxis()

plt.show()

# ============================================================
# SHAP ANALYSIS
# ============================================================

print("\nGenerating SHAP Analysis...")

sample_size = 25

X_shap = X_test[:sample_size]

X_shap_df = pd.DataFrame(
    X_shap,
    columns=feature_names
)

explainer = shap.Explainer(
    rf_model,
    X_shap_df
)

shap_values = explainer(
    X_shap_df
)

# ============================================================
# FIX MULTI-CLASS SHAP
# ============================================================

if len(shap_values.values.shape) == 3:

    shap_values_single = shap.Explanation(
        values=shap_values.values[:, :, 0],
        base_values=shap_values.base_values[:, 0],
        data=shap_values.data,
        feature_names=feature_names
    )

else:

    shap_values_single = shap_values

# ============================================================
# SHAP BEE SWARM PLOT
# ============================================================

shap.plots.beeswarm(
    shap_values_single,
    max_display=10
)

# ============================================================
# SHAP BAR PLOT
# ============================================================

shap.plots.bar(
    shap_values_single,
    max_display=10
)

# ============================================================
# LIME EXPLANATION
# ============================================================

print("\nGenerating LIME Explanation...")

lime_explainer = LimeTabularExplainer(
    training_data=X_train,
    feature_names=feature_names,
    class_names=crop_encoder.classes_,
    mode='classification'
)

sample_index = 5

exp = lime_explainer.explain_instance(
    X_test[sample_index],
    cat_model.predict_proba,
    num_features=10
)

fig = exp.as_pyplot_figure()

plt.title("LIME Local Explanation")

plt.show()

# ============================================================
# CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(14,10))

sns.heatmap(
    dataset.corr(numeric_only=True),
    annot=True,
    cmap='coolwarm'
)

plt.title("Feature Correlation Heatmap")

plt.show()

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report")

print(
    classification_report(
        y_test,
        ensemble_pred
    )
)

# ============================================================
# SAMPLE PREDICTION
# ============================================================

print("\n========== SAMPLE PREDICTION ==========")

sample = X.iloc[0:1]

sample_scaled = scaler.transform(sample)

prediction = ensemble_predict(sample_scaled)

crop_name = crop_encoder.inverse_transform(
    prediction.astype(int).flatten()
)

print("Recommended Crop:", crop_name[0])

# ============================================================
# SAVE MODELS
# ============================================================

joblib.dump(
    rf_model,
    "rf_model.pkl"
)

joblib.dump(
    et_model,
    "et_model.pkl"
)

joblib.dump(
    cat_model,
    "cat_model.pkl"
)

joblib.dump(
    scaler,
    "scaler.pkl"
)

print("\nModels Saved Successfully")

# ============================================================
# END OF IMPLEMENTATION
# ============================================================