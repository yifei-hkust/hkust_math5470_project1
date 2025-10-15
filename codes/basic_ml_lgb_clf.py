import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, KFold
import matplotlib.pyplot as plt
import seaborn as sns
import re, gc
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from lightgbm import LGBMClassifier, early_stopping

# =====================================================================
# Path configuration
# =====================================================================
all_data_path = "/data4/wangyifei_data/wyf_ust/data"
cache_data_path = "data"
png_path = "pngs"

# Load preprocessed training data
app_train = pd.read_csv(f'{cache_data_path}/app_train_v0.csv') 

# =====================================================================
# Exploratory Data Analysis (EDA) helper functions
# =====================================================================
def EDA_series(data):
    """
    Perform exploratory data analysis for a single pandas Series.
    Computes statistics such as missing values, outlier count, type, and distribution characteristics.
    """
    result = {}
    result['count'] = len(data)
    result['missing_count'] = data.isnull().sum()
    result['missing_rate'] = result['missing_count'] / result['count']
    result['count_unique'] = len(data.value_counts(normalize=True))
    data.dropna(inplace=True)
    if data.dtype == 'object':
        result['type'] = 'categorical'
    else:
        result['type'] = 'numeric'
        result['max'] = data.max()
        result['min'] = data.min()
        result['mean'] = data.mean()
        result['std'] = data.std()
        zscore = (data - data.mean()) / data.std()
        result['outlier_count'] = (zscore.abs() > 6).sum()
        result['outlier_rate'] = result['outlier_count'] / result['count']
    if result['count_unique'] <= 2:
        result['type'] = 'binary'
    result = pd.Series(result)
    return result


def EDA_df(data):
    """
    Apply EDA_series() to all columns in a DataFrame.
    Returns a summarized DataFrame containing column-wise data characteristics.
    """
    result = []
    for column in data.columns.tolist():
        tmp = EDA_series(data[column])
        tmp.name = column
        result.append(tmp)
    result = pd.concat(result, axis=1).T
    columns_result = [
        'type', 'count', 'count_unique', 'max', 'min', 'mean', 'std',
        'missing_count', 'missing_rate', 'outlier_count', 'outlier_rate'
    ]
    result = result[columns_result]
    return result


# Perform initial data quality analysis
train_test = EDA_df(app_train)
train_test = train_test.iloc[3:, :]

# Identify features to remove (based on missing rate and uniqueness)
delet_factor = []
for inx in train_test.index.tolist():
    if train_test.loc[inx]['missing_rate'] > 0.9:
        delet_factor.append(inx)
    if train_test.loc[inx]['count_unique'] <= 1:
        delet_factor.append(inx)

delet_factor = np.unique(delet_factor)
app_train.drop(delet_factor, axis=1, inplace=True)

# =====================================================================
# Data preprocessing and standardization
# =====================================================================
train_data = app_train[app_train['TARGET'].notnull()]
test_data = app_train[app_train['TARGET'].isnull()]

# Remove identifier columns
train_data = train_data.drop(['SK_ID_CURR'], axis=1)
skid_test = test_data.pop('SK_ID_CURR')

# Extract labels for supervised learning
target_train = train_data.pop('TARGET')
test_data = test_data.drop(['TARGET'], axis=1)

# Standardize feature distributions
scaler = StandardScaler()
x_train_std = scaler.fit_transform(train_data)
x_test_std = scaler.fit_transform(test_data)
y_train = target_train

# Replace NaN values with zeros after scaling
x_train_std[np.isnan(x_train_std)] = 0
x_test_std[np.isnan(x_test_std)] = 0
x_train = x_train_std

# =====================================================================
# Helper function for visualizing feature importance
# =====================================================================
def display_importances(feature_importance_df_):
    """
    Display and save the top 40 most important features from LightGBM model.
    """
    cols = (
        feature_importance_df_[["feature", "importance"]]
        .groupby("feature").mean()
        .sort_values(by="importance", ascending=False)[:40]
        .index
    )
    best_features = feature_importance_df_.loc[feature_importance_df_.feature.isin(cols)]
    plt.figure(figsize=(8, 10))
    sns.barplot(
        x="importance",
        y="feature",
        data=best_features.sort_values(by="importance", ascending=False)
    )
    plt.title('LightGBM Features (average over folds)')
    plt.savefig(f"{png_path}/lgb_feature.png")
    plt.close()

# =====================================================================
# LightGBM training function with K-Fold cross-validation
# =====================================================================
def LGB(data, num_folds, stratified=False, output=False):
    """
    Train a LightGBM model using K-Fold cross-validation.
    
    Parameters:
        data: Pandas DataFrame containing both train and test samples.
        num_folds: Number of folds for cross-validation.
        stratified: Boolean, whether to use StratifiedKFold.
        output: Boolean, whether to save predictions to CSV.
    
    Returns:
        feature_importance_df: DataFrame of feature importances.
        oof_preds: Out-of-fold predictions for training samples.
    """

    # Step 1: Clean column names (remove non-alphanumeric symbols)
    data = data.rename(columns=lambda x: re.sub('[^A-Za-z0-9_]+', '', x))

    # Step 2: Split into training and test sets
    train_df = data[data['TARGET'].notnull()].copy()
    test_df  = data[data['TARGET'].isnull()].copy()
    del data
    gc.collect()

    # Step 3: Prepare feature columns (exclude identifiers and target variable)
    feats = [
        f for f in train_df.columns
        if f not in ['TARGET', 'SK_ID_CURR', 'SK_ID_BUREAU', 'SK_ID_PREV', 'index']
    ]

    # Convert to float32 for better memory efficiency
    train_df[feats] = train_df[feats].astype(np.float32)
    test_df[feats]  = test_df[feats].astype(np.float32)

    # Step 4: Set up cross-validation folds
    folds = KFold(n_splits=num_folds, shuffle=True, random_state=2025)

    oof_preds = np.zeros(train_df.shape[0], dtype=np.float32)
    sub_preds = np.zeros(test_df.shape[0], dtype=np.float32)
    feature_importance_df = pd.DataFrame()

    # Step 5: Train model fold-by-fold
    for n_fold, (train_idx, valid_idx) in enumerate(folds.split(train_df[feats], train_df['TARGET'])):
        train_x, train_y = train_df[feats].iloc[train_idx], train_df['TARGET'].iloc[train_idx]
        valid_x, valid_y = train_df[feats].iloc[valid_idx], train_df['TARGET'].iloc[valid_idx]

        # GPU-accelerated LightGBM configuration
        clf = LGBMClassifier(
            device='gpu',
            gpu_platform_id=2,
            gpu_device_id=2,
            n_estimators=10000,
            learning_rate=0.01,
            num_leaves=30,
            max_bin=255,
            n_jobs=32,
            verbose=-1
        )

        # Fit model and apply early stopping
        clf.fit(
            train_x, train_y,
            eval_set=[(train_x, train_y), (valid_x, valid_y)],
            eval_metric='auc',
            callbacks=[early_stopping(stopping_rounds=200)]
        )

        # Predict and record validation/test results
        oof_preds[valid_idx] = clf.predict_proba(valid_x, num_iteration=clf.best_iteration_)[:, 1]
        sub_preds += clf.predict_proba(test_df[feats], num_iteration=clf.best_iteration_)[:, 1] / folds.n_splits

        # Collect feature importance data
        fold_importance_df = pd.DataFrame({
            "feature": feats,
            "importance": clf.feature_importances_,
            "fold": n_fold + 1
        })
        feature_importance_df = pd.concat([feature_importance_df, fold_importance_df], axis=0)

        print(f'Fold {n_fold + 1:2d} AUC : {roc_auc_score(valid_y, oof_preds[valid_idx]):.6f}')
        del clf, train_x, train_y, valid_x, valid_y
        gc.collect()

    # Step 6: Evaluate model performance on all folds
    print('Full AUC score %.6f' % roc_auc_score(train_df['TARGET'], oof_preds))

    # Step 7: Save output predictions if requested
    if output:
        test_df['TARGET'] = sub_preds
        test_df[['SK_ID_CURR', 'TARGET']].to_csv(f'{cache_data_path}/lgb_v0.csv', index=False)

    # Step 8: Display feature importance
    display_importances(feature_importance_df)
    return feature_importance_df, oof_preds

# =====================================================================
# Data type inspection and automatic conversion for object columns
# =====================================================================
print("Data type statistics:")
print(app_train.dtypes.value_counts())

print("\nObject-type columns:")
object_columns = app_train.select_dtypes(include=['object']).columns
print(object_columns.tolist())

# Attempt to convert object columns to numeric values
for col in object_columns:
    try:
        app_train[col] = pd.to_numeric(app_train[col], errors='raise')
        print(f"Successfully converted column: {col}")
    except ValueError:
        print(f"Column {col} contains non-numeric data and requires special handling")

# =====================================================================
# Run LightGBM training and save results
# =====================================================================
feature_importance_df, oof_preds = LGB(app_train, num_folds=10, stratified=False, output=True)
pd.DataFrame(oof_preds).to_csv(f'{cache_data_path}/lgb_cv_Preds_v0.csv', index=False)
