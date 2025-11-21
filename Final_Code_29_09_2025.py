#%% Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix, 
                             roc_auc_score, accuracy_score)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
import warnings
warnings.filterwarnings('ignore')


#  Set global font settings for publication-quality figures
plt.rcParams.update({
    'font.size': 15,
    'axes.titlesize': 15,
    'axes.labelsize': 15,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'legend.fontsize': 15,
    'figure.dpi': 300,
    'figure.figsize': (8, 6)
})


#%% ================== LOAD DATA ==================
file_path = r"C:/Users/hp/Desktop/Prof_Atombo_Papers_to_Work_On/Code/Data_2.xlsx"

try:
    df = pd.read_excel(file_path)
    print("Data loaded successfully.")
except FileNotFoundError:
    raise FileNotFoundError(f"File not found at: {file_path}")

# Handle missing target values
target_col = 'ACCIDENT SEVERITY'
df = df.dropna(subset=[target_col])

#%% ================== TYPE CONVERSION ==================
# Convert all categorical columns to strings
cat_cols = df.select_dtypes(include=['object', 'category']).columns
df[cat_cols] = df[cat_cols].astype(str)

# Convert target to string for consistent encoding
df[target_col] = df[target_col].astype(str)

#%% ================== EDA SECTION ==================
print("=== Initial Data Overview ===")
print(f"Dataset Shape: {df.shape}")
print("\nTarget Distribution:")
print(df[target_col].value_counts(normalize=True))

# Visualize target distribution
plt.figure(figsize=(8,6))
sns.countplot(data=df, x=target_col, order=df[target_col].value_counts().index)
plt.title('Crash Severity Distribution', fontsize=15)
plt.xticks(rotation=45)
plt.xlabel('Crash Severity', fontsize=15)
plt.ylabel('Count', fontsize=15)
plt.tight_layout()
plt.show()


#%% ================== CRASH FREQUENCY BY CATEGORY (UPDATED) ==================
from openpyxl import Workbook
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import ColorScaleRule
import pandas as pd
import numpy as np

# Create analysis copy of dataframe
df_analysis = df.copy()

# Bin numerical variables into categorical ranges
def bin_numerical(df, col_name, bins, labels):
    if col_name in df.columns:
        df[col_name] = pd.cut(df[col_name], bins=bins, labels=labels, include_lowest=True)
        print(f"Binned '{col_name}' into categories")
    return df

# Bin Road Width
road_width_bins = [0, 5, 10, 15, np.inf]
road_width_labels = ["<5m", "5-10m", "10-15m", "15m+"]
df_analysis = bin_numerical(df_analysis, 'Road Width', road_width_bins, road_width_labels)

# Bin Driver Age
age_bins = [0, 21, 65, np.inf]
age_labels = ["<21", "21-65", "65+"]
df_analysis = bin_numerical(df_analysis, 'Driver Age', age_bins, age_labels)

# Updated expected categorical features list
expected_categorical_features = [
    'Road Width', 
    'Surface Repair', 
    'Location Type', 
    'Traffic Control', 
    'Drinking/Drugged Driving',
    'Drivers Error', 
    'Driver Age',
    'Weather',
    'Lighting Conditions', 
    'Collision Type', 
    'Vehicle Manoeuvre'
]

# Find matching columns (case-insensitive)
categorical_features = []
for pattern in expected_categorical_features:
    pattern_lower = pattern.lower()
    matches = [col for col in df_analysis.columns if pattern_lower in col.lower()]
    
    if matches:
        match = matches[0]
        if match not in categorical_features:
            categorical_features.append(match)
            print(f"Matched '{match}' to pattern '{pattern}'")

# Add other categorical/object columns
other_cat_cols = [
    col for col in df_analysis.select_dtypes(include=['object', 'category']).columns 
    if col not in categorical_features and col != target_col
]
categorical_features += other_cat_cols

print("\nFinal categorical features:")
print(categorical_features)

# Create Excel workbook
wb = Workbook()
wb.remove(wb.active)

# Process each categorical feature
for col in categorical_features:
    # Handle NaN values
    clean_col = df_analysis[col].fillna('Missing')
    clean_target = df_analysis[target_col].fillna('Unknown')
    
    # Create frequency table
    freq_table = pd.crosstab(
        index=clean_col,
        columns=clean_target,
        margins=True,
        margins_name='Total'
    ).reset_index()
    
    # Rename first column to 'Category'
    freq_table = freq_table.rename(columns={freq_table.columns[0]: 'Category'})
    
    # Ensure all count columns are numeric
    count_columns = [c for c in freq_table.columns if c != 'Category']
    for count_col in count_columns:
        freq_table[count_col] = pd.to_numeric(freq_table[count_col], errors='coerce').fillna(0)
    
    # Calculate percentages
    severity_cols = [c for c in count_columns if c != 'Total']
    for severity in severity_cols:
        with np.errstate(divide='ignore', invalid='ignore'):
            freq_table[f'{severity} %'] = np.where(
                freq_table['Total'] > 0,
                (freq_table[severity] / freq_table['Total'] * 100),
                0
            )
        freq_table[f'{severity} %'] = freq_table[f'{severity} %'].round(2)
    
    # Calculate overall percentage
    total_crashes = freq_table.at[freq_table.index[-1], 'Total']
    freq_table['% of Total Crashes'] = (freq_table['Total'] / total_crashes * 100).round(2)
    
    # Create Excel sheet
    ws = wb.create_sheet(title=col[:31])
    
    # Write data to sheet
    for r in dataframe_to_rows(freq_table, index=False, header=True):
        ws.append(r)
    
    # Conditional formatting for severity %
    header_row = next(ws.iter_rows(min_row=1, max_row=1, values_only=False))
    header_mapping = {cell.value: cell.column_letter for cell in header_row if cell.value}
    
    for severity in severity_cols:
        col_name = f'{severity} %'
        if col_name in header_mapping:
            col_letter = header_mapping[col_name]
            start_cell = f"{col_letter}2"
            end_cell = f"{col_letter}{ws.max_row}"
            color_rule = ColorScaleRule(
                start_type='min', start_color='FFFFFF',
                end_type='max', end_color='FF0000'
            )
            ws.conditional_formatting.add(f"{start_cell}:{end_cell}", color_rule)
    
    # Auto-adjust column widths
    for column in ws.columns:
        max_length = 0
        for cell in column:
            try:
                value = str(cell.value) if cell.value is not None else ""
                if len(value) > max_length:
                    max_length = len(value)
            except:
                pass
        adjusted_width = max_length + 2
        ws.column_dimensions[column[0].column_letter].width = adjusted_width

# Save workbook
output_path = "Crash_Frequency_Tables_Complete.xlsx"
wb.save(output_path)
print(f"\nReport saved to {output_path}")

# Display sample table
if categorical_features:
    sample_col = categorical_features[0]
    sample_table = pd.crosstab(
        df_analysis[sample_col].fillna('Missing'),
        df_analysis[target_col].fillna('Unknown'),
        margins=True
    ).head(5)
    print(f"\nSample table for '{sample_col}':")
    print(sample_table)
else:
    print("No categorical features available")

#%% ================== DATA PREPROCESSING ==================
# Separate features and target
X = df.drop(columns=[target_col])
y = df[target_col]

# Identify feature types
numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features_ml = X.select_dtypes(include='object').columns.tolist()

# Create preprocessing pipelines
numeric_transformer = make_pipeline(
    SimpleImputer(strategy='median'),
    StandardScaler()
)

categorical_transformer = make_pipeline(
    SimpleImputer(strategy='most_frequent', fill_value='missing'),
    OneHotEncoder(handle_unknown='ignore', sparse_output=False)
)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features_ml)
    ],
    remainder='passthrough'
)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Encode target
le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train.astype(str))
y_test_encoded = le.transform(y_test.astype(str))

#%% ================== MODEL TRAINING ==================
# Define models with balanced class weights
models = {
    'Logistic Regression': LogisticRegression(multi_class='multinomial', 
                                            solver='lbfgs', 
                                            max_iter=1000,
                                            class_weight='balanced'),
    'Random Forest': RandomForestClassifier(class_weight='balanced', 
                                          random_state=42),
    'XGBoost': XGBClassifier(use_label_encoder=False, 
                            eval_metric='mlogloss',
                            objective='multi:softmax')
}

trained_pipelines = {}
results = []
predictions_dict = {}

for name, model in models.items():
    try:
        # Create and store pipeline
        pipeline = make_pipeline(
            preprocessor,
            SMOTE(random_state=42),
            model
        )
        pipeline.fit(X_train, y_train_encoded)
        trained_pipelines[name] = pipeline

        # Predictions
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)
        
        # Store predictions for later analysis
        predictions_dict[name] = {
            'y_pred': y_pred,
            'y_proba': y_proba,
            'y_pred_labels': le.inverse_transform(y_pred)
        }
        
        # Metrics
        accuracy = accuracy_score(y_test_encoded, y_pred)
        try:
            roc_auc = roc_auc_score(y_test_encoded, y_proba, multi_class='ovr')
        except Exception as e:
            roc_auc = None
            print(f"ROC AUC calculation failed for {name}: {str(e)}")
        
        report = classification_report(y_test_encoded, y_pred, output_dict=True)
        
        # Store results
        results.append({
            'Model': name,
            'Accuracy': accuracy,
            'ROC AUC': roc_auc,
            'Precision (Weighted)': report['weighted avg']['precision'],
            'Recall (Weighted)': report['weighted avg']['recall'],
            'F1 (Weighted)': report['weighted avg']['f1-score']
        })
        
        # Plot confusion matrix
        cm = confusion_matrix(y_test_encoded, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=le.classes_, yticklabels=le.classes_,
                    annot_kws={"size": 13})
        plt.title(f'{name} Confusion Matrix', fontsize=15)
        plt.ylabel('True Label', fontsize=15)
        plt.xlabel('Predicted Label', fontsize=15)
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"Error training {name}: {str(e)}")
        continue

# Display results
results_df = pd.DataFrame(results)
print("\n=== Model Performance ===")
print(results_df.to_string(index=False))

#%% ================== IDENTIFY AND SAVE HIGH-RISK CRASHES ==================
print("\n=== Identifying High-Risk Crashes ===")

# First, let's understand what's actually in your data
print(f"Target column name: {target_col}")
print(f"Unique values in target column: {df[target_col].unique()}")
print(f"Label encoder classes: {le.classes_}")
print(f"Data type of target column: {df[target_col].dtype}")

# Determine what severity classes actually exist in your data
actual_classes = le.classes_
print(f"\nActual severity classes found: {actual_classes}")

# Since the predefined severity mapping doesn't match your data,
# let's use the actual classes from your data and determine severity order
severity_order = df[target_col].value_counts().index.tolist()
print(f"Severity categories by frequency: {severity_order}")

# Use the original approach - assume the last category in frequency order is most severe
most_severe_class = severity_order[-1]
most_severe_encoded = le.transform([most_severe_class])[0]
print(f"Most severe category identified: {most_severe_class}")

# Select best performing model
best_model_name = results_df.loc[results_df['Accuracy'].idxmax(), 'Model']
print(f"Best performing model: {best_model_name}")

# Get predictions from best model
best_pipeline = trained_pipelines[best_model_name]
best_predictions = predictions_dict[best_model_name]

# Predict on entire dataset for comprehensive analysis
X_full = df.drop(columns=[target_col])
y_full_pred = best_pipeline.predict(X_full)
y_full_proba = best_pipeline.predict_proba(X_full)

# Create comprehensive results dataframe
high_risk_analysis = df.copy()
high_risk_analysis['Predicted_Severity'] = le.inverse_transform(y_full_pred)
high_risk_analysis['Actual_Severity'] = df[target_col]

# Add probability columns for each severity class
for i, class_name in enumerate(le.classes_):
    high_risk_analysis[f'Prob_{class_name}'] = y_full_proba[:, i]

# Add risk score (probability of most severe class)
high_risk_analysis['Risk_Score'] = y_full_proba[:, most_severe_encoded]

# Identify high-risk crashes (multiple criteria)
# 1. Predicted as most severe
high_risk_predicted = high_risk_analysis['Predicted_Severity'] == most_severe_class

# 2. High probability of most severe (>0.5)
high_risk_probability = high_risk_analysis['Risk_Score'] > 0.5

# 3. Combined criteria
high_risk_analysis['Is_High_Risk'] = high_risk_predicted | high_risk_probability

# Sort by risk score
high_risk_analysis = high_risk_analysis.sort_values('Risk_Score', ascending=False)

# Save full analysis to CSV
full_output_path = "crash_severity_full_analysis.csv"
high_risk_analysis.to_csv(full_output_path, index=False)
print(f"\nFull analysis saved to: {full_output_path}")

# Extract and save high-risk crashes only
high_risk_crashes = high_risk_analysis[high_risk_analysis['Is_High_Risk']]
high_risk_output_path = "high_risk_crashes_identified.csv"
high_risk_crashes.to_csv(high_risk_output_path, index=False)
print(f"High-risk crashes saved to: {high_risk_output_path}")

# Print summary statistics
print(f"\n=== High-Risk Crash Summary ===")
print(f"Total crashes analyzed: {len(high_risk_analysis)}")
print(f"High-risk crashes identified: {len(high_risk_crashes)}")
print(f"Percentage of high-risk crashes: {len(high_risk_crashes)/len(high_risk_analysis)*100:.2f}%")

# Display top 10 highest risk crashes
print("\nTop 10 Highest Risk Crashes:")
print(high_risk_crashes[['Risk_Score', 'Actual_Severity', 'Predicted_Severity']].head(10))

# Risk distribution visualization
plt.figure(figsize=(10, 6))
plt.subplot(1, 2, 1)
plt.hist(high_risk_analysis['Risk_Score'], bins=30, edgecolor='black', alpha=0.7)
plt.xlabel('Risk Score', fontsize=15)
plt.ylabel('Frequency', fontsize=15)
plt.title('Distribution of Risk Scores', fontsize=15)
plt.axvline(x=0.5, color='red', linestyle='--', label='High Risk Threshold')
plt.legend()

plt.subplot(1, 2, 2)
risk_categories = pd.cut(high_risk_analysis['Risk_Score'], 
                        bins=[0, 0.25, 0.5, 0.75, 1.0],
                        labels=['Low', 'Medium', 'High', 'Very High'])
risk_categories.value_counts().plot(kind='bar')
plt.xlabel('Risk Category', fontsize=15)
plt.ylabel('Count', fontsize=15)
plt.title('Crash Risk Categories', fontsize=15)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

#%% ================== MULTICLASS ROC CURVES ==================
n_classes = len(le.classes_)
y_test_bin = label_binarize(y_test_encoded, classes=np.arange(n_classes))

for name, pipeline in trained_pipelines.items():
    try:
        y_score = pipeline.predict_proba(X_test)
        
        # Compute ROC curve and ROC area for each class
        fpr, tpr, roc_auc = {}, {}, {}
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Aggregate micro-average ROC
        fpr["micro"], tpr["micro"], _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        
        # Plot all ROC curves
        plt.figure(figsize=(10, 8))
        colors = plt.cm.rainbow(np.linspace(0, 1, n_classes))
        for i, color in zip(range(n_classes), colors):
            plt.plot(fpr[i], tpr[i], color=color,
                     label=f'Class {le.classes_[i]} (AUC = {roc_auc[i]:.2f})')
        
        plt.plot(fpr["micro"], tpr["micro"],
                 label=f'Micro-average (AUC = {roc_auc["micro"]:.2f})',
                 color='deeppink', linestyle=':')
        
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate', fontsize=15)
        plt.ylabel('True Positive Rate', fontsize=15)
        plt.title(f'{name} - Multiclass ROC Curves', fontsize=15)
        plt.legend(loc="lower right", fontsize=15)
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"ROC error for {name}: {str(e)}")

#%% ================== FEATURE IMPORTANCE ==================
for name, pipeline in trained_pipelines.items():
    try:
        model = pipeline.steps[-1][1]
        if hasattr(model, 'feature_importances_'):
            # Get feature names
            numeric_names = numeric_features
            cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehotencoder']
            categorical_names = cat_encoder.get_feature_names_out(categorical_features_ml)
            all_features = numeric_names + list(categorical_names)
            
            importances = model.feature_importances_
            indices = np.argsort(importances)[-10:]
            
            plt.figure(figsize=(10, 8))
            plt.title(f'{name} - Feature Importances', fontsize=15)
            plt.barh(range(len(indices)), importances[indices], align='center')
            plt.yticks(range(len(indices)), [all_features[i] for i in indices], 
                      fontsize=15)
            plt.xlabel('Relative Importance', fontsize=15)
            plt.tight_layout()
            plt.show()
            
            # Save feature importances to CSV
            feature_importance_df = pd.DataFrame({
                'Feature': all_features,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            
            feature_importance_df.to_csv(f'{name}_feature_importances.csv', index=False)
            print(f"Feature importances saved to: {name}_feature_importances.csv")
            
    except Exception as e:
        print(f"Feature importance error for {name}: {str(e)}")

#%% ================== ASSOCIATION RULES (USING HIGH-RISK DATA) ==================
from mlxtend.frequent_patterns import apriori, association_rules

print("\n=== Association Rule Mining on High-Risk Crashes ===")

# Use the high-risk crashes identified from ML models
if len(high_risk_crashes) > 0:
    print(f"Performing ARM on {len(high_risk_crashes)} high-risk crashes")
    
    # Prepare data for ARM (exclude prediction columns)
    cols_to_exclude = ['Predicted_Severity', 'Actual_Severity', 'Risk_Score', 'Is_High_Risk'] + \
                     [col for col in high_risk_crashes.columns if col.startswith('Prob_')]
    
    arm_data = high_risk_crashes.drop(columns=cols_to_exclude)
    
    # Convert to binary features
    binary_df = pd.get_dummies(arm_data.astype(str))
    
    # Adjust min_support based on dataset size
    min_support = max(0.05, 10 / len(high_risk_crashes))  # At least 10 occurrences
    print(f"Using minimum support: {min_support:.3f}")
    
    frequent_itemsets = apriori(binary_df, min_support=min_support, use_colnames=True)
    
    if not frequent_itemsets.empty:
        # Generate association rules
        rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.2)
        
        if not rules.empty:
            # Sort by confidence and select top rules
            rules = rules.sort_values('confidence', ascending=False).head(30)
            
            # Select relevant columns for display
            rules_display = rules[['antecedents', 'consequents', 'support', 'confidence', 
                                   'lift', 'leverage', 'conviction', 'zhangs_metric']]
            
            # Save results to CSV
            rules_output_path = "high_risk_association_rules.csv"
            rules_display.to_csv(rules_output_path, index=False)
            print(f"Association rules saved to: {rules_output_path}")
            
            # Also save to text file for easy viewing
            text_output_path = "high_risk_association_rules.txt"
            with open(text_output_path, 'w') as file:
                file.write(f"=== Association Rules for High-Risk Crashes ===\n")
                file.write(f"Total high-risk crashes analyzed: {len(high_risk_crashes)}\n")
                file.write(f"Minimum support used: {min_support:.3f}\n\n")
                file.write(rules_display.to_string())
                file.write("\n")
            
            # Console output
            print(f"\n=== Top Association Rules for High-Risk Crashes ===")
            print(rules_display.head(10).to_string())
            
            # Visualize top rules
            if len(rules) > 0:
                top_rules = rules.head(10)
                
                fig, axes = plt.subplots(1, 2, figsize=(14, 6))
                
                # Confidence vs Support
                axes[0].scatter(top_rules['support'], top_rules['confidence'], 
                               s=top_rules['lift']*50, alpha=0.6)
                axes[0].set_xlabel('Support', fontsize=15)
                axes[0].set_ylabel('Confidence', fontsize=15)
                axes[0].set_title('Support vs Confidence (Size = Lift)', fontsize=15)
                axes[0].grid(True, alpha=0.3)
                
                # Lift vs Confidence
                axes[1].scatter(top_rules['confidence'], top_rules['lift'], 
                               s=top_rules['support']*1000, alpha=0.6)
                axes[1].set_xlabel('Confidence', fontsize=15)
                axes[1].set_ylabel('Lift', fontsize=15)
                axes[1].set_title('Confidence vs Lift (Size = Support)', fontsize=15)
                axes[1].grid(True, alpha=0.3)
                
                plt.tight_layout()
                plt.show()
        else:
            print("No association rules found with the specified thresholds")
    else:
        print("No frequent itemsets found with the specified minimum support")
else:
    print("No high-risk crashes identified for Association Rule Mining")

print("\n=== Analysis Complete ===")
print("Generated files:")
print("1. Crash_Frequency_Tables_Complete.xlsx - Frequency analysis by categories")
print("2. crash_severity_full_analysis.csv - Full dataset with predictions and risk scores")
print("3. high_risk_crashes_identified.csv - High-risk crashes for further analysis")
print("4. [Model]_feature_importances.csv - Feature importance for each model")
print("5. high_risk_association_rules.csv - Association rules for high-risk crashes")
print("6. high_risk_association_rules.txt - Text version of association rules")