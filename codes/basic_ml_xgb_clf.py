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
from xgboost import XGBClassifier

# Define paths for data, cache, and output images
all_data_path = "/data4/wangyifei_data/wyf_ust/data"
cache_data_path = "data"
png_path = "pngs"

# Load the main dataset
app_train = pd.read_csv(f'{cache_data_path}/app_train_v0.csv')

def EDA_series(data):
    """
    Perform exploratory data analysis (EDA) on a single pandas Series.

    Parameters:
        data (pd.Series): The column of data to analyze.

    Returns:
        pd.Series: A summary containing statistics such as count, missing rate, 
                   unique count, outlier count, etc.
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
    Perform EDA on an entire DataFrame by analyzing each column.

    Parameters:
        data (pd.DataFrame): The dataset to analyze.

    Returns:
        pd.DataFrame: A summary table containing statistics for all columns.
    """
    result = []
    for column in data.columns.tolist():
        tmp = EDA_series(data[column])
        tmp.name = column
        result.append(tmp)
    result = pd.concat(result, axis=1).T
    columns_result = ['type','count','count_unique','max','min','mean','std',
                      'missing_count','missing_rate','outlier_count','outlier_rate']
    result = result[columns_result]
    return result

# Run EDA on training data
train_test = EDA_df(app_train)
train_test = train_test.iloc[3:, :]

# Identify features to drop (too many missing values or low variance)
delet_factor = []
for inx in train_test.index.tolist():
    if train_test.loc[inx]['missing_rate'] > 0.9:
        delet_factor.append(inx)
    if train_test.loc[inx]['count_unique'] <= 1:
        delet_factor.append(inx)
delet_factor = np.unique(delet_factor)

# Drop the identified columns
app_train.drop(delet_factor, axis=1, inplace=True)

# Split into train and test sets based on TARGET availability
train_data = app_train[app_train['TARGET'].notnull()]
test_data = app_train[app_train['TARGET'].isnull()]

# Remove SK_ID_CURR from training data
train_data = train_data.drop(['SK_ID_CURR'], axis=1)
skid_test = test_data.pop('SK_ID_CURR')

# Separate target labels
target_train = train_data.pop('TARGET')
test_data = test_data.drop(['TARGET'], axis=1)

# Standardize features
scaler = StandardScaler()
x_train_std = scaler.fit_transform(train_data)
x_test_std = scaler.fit_transform(test_data)
y_train = target_train

# Replace any remaining NaN values with zeros
x_train_std[np.isnan(x_train_std)] = 0
x_test_std[np.isnan(x_test_std)] = 0
x_train = x_train_std

def display_importances(feature_importance_df_):
    """
    Visualize feature importance from the XGBoost model.

    Parameters:
        feature_importance_df_ (pd.DataFrame): Feature importance values.
    """
    cols = feature_importance_df_[["feature", "importance"]] \
        .groupby("feature").mean().sort_values(by="importance", ascending=False)[:40].index
    best_features = feature_importance_df_.loc[feature_importance_df_.feature.isin(cols)]
    plt.figure(figsize=(8, 10))
    sns.barplot(x="importance", y="feature",
                data=best_features.sort_values(by="importance", ascending=False))
    plt.title('XGBoost Feature Importance (Top 40)')
    plt.savefig(f"{png_path}/xgb_feature.png")
    plt.close()

def XGB(data, num_folds, stratified=False, output=False):
    """
    Train an XGBoost model using K-Fold cross-validation.

    Parameters:
        data (pd.DataFrame): Input data containing both training and test sets.
        num_folds (int): Number of folds for K-Fold validation.
        stratified (bool): Whether to use StratifiedKFold (not used here).
        output (bool): Whether to save predictions to CSV.

    Returns:
        (pd.DataFrame, np.ndarray): Feature importance DataFrame and OOF predictions.
    """
    # Step 1: Clean column names (remove illegal characters)
    data = data.rename(columns=lambda x: re.sub('[^A-Za-z0-9_]+', '', x))

    # Step 2: Split training and test sets
    train_df = data[data['TARGET'].notnull()].copy()
    test_df  = data[data['TARGET'].isnull()].copy()
    del data; gc.collect()

    # Step 3: Prepare feature list (exclude identifiers and target column)
    feats = [f for f in train_df.columns if f not in ['TARGET','SK_ID_CURR','SK_ID_BUREAU','SK_ID_PREV','index']]
    train_df[feats] = train_df[feats].astype(np.float32)
    test_df[feats]  = test_df[feats].astype(np.float32)

    # Step 4: Initialize K-Fold cross-validation
    folds = KFold(n_splits=num_folds, shuffle=True, random_state=2025)

    oof_preds = np.zeros(train_df.shape[0], dtype=np.float32)
    sub_preds = np.zeros(test_df.shape[0], dtype=np.float32)
    feature_importance_df = pd.DataFrame()

    # Step 5: Train across folds
    for n_fold, (train_idx, valid_idx) in enumerate(folds.split(train_df[feats], train_df['TARGET'])):
        train_x, train_y = train_df[feats].iloc[train_idx], train_df['TARGET'].iloc[train_idx]
        valid_x, valid_y = train_df[feats].iloc[valid_idx], train_df['TARGET'].iloc[valid_idx]

        # GPU-accelerated XGBoost model configuration
        clf = XGBClassifier(
            device='gpu',
            gpu_platform_id=2,
            gpu_device_id=2,
            eval_metric='auc',
            n_estimators=10000,
            learning_rate=0.01,
            num_leaves=30,
            max_bin=255,
            n_jobs=32,
            verbose=100,
            early_stopping_rounds=100,
        )

        # Fit model and evaluate
        clf.fit(train_x, train_y, eval_set=[(train_x, train_y), (valid_x, valid_y)])

        # Store predictions and feature importance
        oof_preds[valid_idx] = clf.predict_proba(valid_x)[:, 1]
        sub_preds += clf.predict_proba(test_df[feats])[:, 1] / folds.n_splits

        fold_importance_df = pd.DataFrame({
            "feature": feats,
            "importance": clf.feature_importances_,
            "fold": n_fold + 1
        })
        feature_importance_df = pd.concat([feature_importance_df, fold_importance_df], axis=0)

        print(f'Fold {n_fold + 1:2d} AUC : {roc_auc_score(valid_y, oof_preds[valid_idx]):.6f}')
        del clf, train_x, train_y, valid_x, valid_y
        gc.collect()

    print('Full AUC score %.6f' % roc_auc_score(train_df['TARGET'], oof_preds))

    # Step 6: Optionally save output files
    if output:
        test_df['TARGET'] = sub_preds
        test_df[['SK_ID_CURR', 'TARGET']].to_csv(f'{cache_data_path}/xgb_v0.csv', index=False)

    display_importances(feature_importance_df)
    return feature_importance_df, oof_preds

# Train and evaluate model
feature_importance_df, oof_preds = XGB(app_train, num_folds=10, stratified=False, output=True)

# Save out-of-fold predictions
pd.DataFrame(oof_preds).to_csv(f'{cache_data_path}/xgb_cv_Preds_v0.csv', index=False)
