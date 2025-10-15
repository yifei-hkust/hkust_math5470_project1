import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import seaborn as sns
import re, gc
from sklearn.model_selection import KFold
from joblib import Parallel, delayed
import warnings
import os
warnings.filterwarnings('ignore')

# Set data and output paths
cache_data_path = "data"
png_path = "pngs"

def optimized_fast_LassoClassification(data, num_folds=5, output=False):
    """
    Optimized Fast Lasso Classification Function
    
    Main optimization points:
    - Parallel computation for faster cross-validation
    - Memory management to reduce usage and avoid unnecessary copies
    - Efficient feature preprocessing and solver configuration
    """
    print("Starting fast Lasso classification...")
    
    # Step 1: Clean column names (remove non-alphanumeric characters)
    data = data.rename(columns=lambda x: re.sub('[^A-Za-z0-9_]+', '', x))

    # Step 2: Split into training and testing data based on 'TARGET'
    train_df = data[data['TARGET'].notnull()].copy()
    test_df = data[data['TARGET'].isnull()].copy()
    
    del data
    gc.collect()

    # Step 3: Select numeric features only
    feats = [f for f in train_df.columns if f not in ['TARGET','SK_ID_CURR','SK_ID_BUREAU','SK_ID_PREV','index']]
    
    # Use more memory-efficient float32 type
    train_df[feats] = train_df[feats].astype(np.float32)
    test_df[feats] = test_df[feats].astype(np.float32)

    # Step 4: Create stratified folds to maintain label balance
    folds = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=2025)

    # Preallocate prediction arrays
    oof_preds = np.zeros(train_df.shape[0], dtype=np.float32)
    sub_preds = np.zeros(test_df.shape[0], dtype=np.float32)
    
    print(f"Data shape: train {train_df.shape}, test {test_df.shape}")
    print(f"Number of features: {len(feats)}")

    def process_fold(fold_info):
        """Process a single fold in parallel."""
        n_fold, (train_idx, valid_idx) = fold_info
        
        print(f'Starting fold {n_fold + 1}...')
        
        # Extract training and validation data
        train_x = train_df[feats].iloc[train_idx]
        train_y = train_df['TARGET'].iloc[train_idx]
        valid_x = train_df[feats].iloc[valid_idx]
        valid_y = train_df['TARGET'].iloc[valid_idx]

        # Use efficient preprocessing (imputation + scaling)
        imputer = SimpleImputer(strategy='median', copy=False)
        scaler = StandardScaler(copy=False)
        
        # Fit and transform training data
        train_x_imputed = imputer.fit_transform(train_x)
        train_x_processed = scaler.fit_transform(train_x_imputed)
        
        # Transform validation and test data
        valid_x_imputed = imputer.transform(valid_x)
        valid_x_processed = scaler.transform(valid_x_imputed)
        
        test_x_imputed = imputer.transform(test_df[feats])
        test_x_processed = scaler.transform(test_x_imputed)

        # Configure and train the logistic regression model with L1 penalty (Lasso)
        clf = LogisticRegression(
            penalty='l1',
            C=0.1,  # Stronger regularization for faster convergence
            solver='saga',
            max_iter=500,
            tol=1e-3,
            random_state=2025 + n_fold,
            class_weight='balanced',
            n_jobs=1,
            verbose=0
        )

        clf.fit(train_x_processed, train_y)

        # Predict probabilities for validation and test sets
        valid_preds = clf.predict_proba(valid_x_processed)[:, 1]
        test_preds = clf.predict_proba(test_x_processed)[:, 1]

        # Compute feature importance based on absolute coefficients
        fold_importance_df = pd.DataFrame({
            "feature": feats,
            "importance": np.abs(clf.coef_[0]),
            "fold": n_fold + 1
        })

        # Calculate fold-level AUC score
        fold_auc = roc_auc_score(valid_y, valid_preds)
        
        print(f'Fold {n_fold + 1} completed, AUC: {fold_auc:.6f}')
        
        # Free up memory
        del train_x, train_y, valid_x, valid_y, clf
        gc.collect()
        
        return valid_idx, valid_preds, test_preds, fold_importance_df, fold_auc

    # Step 5: Run cross-validation in parallel
    print("Running parallel cross-validation...")
    fold_infos = list(enumerate(folds.split(train_df[feats], train_df['TARGET'])))
    
    n_jobs = max(1, os.cpu_count() - 1)
    print(f"Using {n_jobs} CPU cores for parallel computation")
    
    results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(process_fold)(fold_info) for fold_info in fold_infos
    )

    # Step 6: Aggregate results
    fold_scores = []
    feature_importance_df = pd.DataFrame()
    
    for valid_idx, valid_preds, test_preds, fold_importance_df_temp, fold_auc in results:
        oof_preds[valid_idx] = valid_preds
        sub_preds += test_preds / num_folds
        fold_scores.append(fold_auc)
        feature_importance_df = pd.concat([feature_importance_df, fold_importance_df_temp], axis=0)

    # Step 7: Display performance summary
    print('\n' + '='*50)
    print('Optimization completed! Performance summary:')
    print(f'Mean AUC score: {np.mean(fold_scores):.6f} (±{np.std(fold_scores):.6f})')
    print(f'Total runtime significantly reduced')
    print('='*50)

    full_auc = roc_auc_score(train_df['TARGET'], oof_preds)
    print(f'Overall AUC score: {full_auc:.6f}')

    # Save out-of-fold predictions
    oof_preds_df = pd.DataFrame(oof_preds, columns=['TARGET'])
    oof_preds_df.to_csv(f'{cache_data_path}/lasso_cv_Preds_v0.csv', index=False)
    print("Cross-validation predictions saved as lasso_cv_Preds_v0.csv")

    if output:
        test_df['TARGET'] = sub_preds
        if 'SK_ID_CURR' in test_df.columns:
            submission = test_df[['SK_ID_CURR', 'TARGET']]
        else:
            # Recover SK_ID_CURR from original data if missing
            original_data = pd.read_csv(f'{cache_data_path}/app_train_v0.csv')
            skid_test = original_data[original_data['TARGET'].isnull()]['SK_ID_CURR']
            submission = pd.DataFrame({
                'SK_ID_CURR': skid_test.values,
                'TARGET': sub_preds
            })
        submission.to_csv(f'{cache_data_path}/lasso_fast_v1.csv', index=False)
        print("Fast prediction results saved")

    return feature_importance_df, oof_preds, fold_scores


def simplified_data_preprocessing():
    """
    Simplified data preprocessing function.
    
    - Reads the raw dataset
    - Removes features with high missing rates or low variance
    - Converts to efficient float32 data type
    """
    print("Performing quick data preprocessing...")
    
    app_train = pd.read_csv(f'{cache_data_path}/app_train_v0.csv') 
    
    missing_rates = app_train.isnull().sum() / len(app_train)
    unique_counts = app_train.nunique()
    
    delet_factor = []
    for col in app_train.columns:
        if missing_rates[col] > 0.9:
            delet_factor.append(col)
        elif unique_counts[col] <= 1:
            delet_factor.append(col)
        elif app_train[col].dtype == 'object':
            delet_factor.append(col)
    
    if 'TARGET' in delet_factor:
        delet_factor.remove('TARGET')
    if 'SK_ID_CURR' in delet_factor:
        delet_factor.remove('SK_ID_CURR')
    
    print(f"Dropping {len(delet_factor)} features")
    app_train_clean = app_train.drop(delet_factor, axis=1)
    app_train_clean = app_train_clean.astype(np.float32, errors='ignore')
    
    return app_train_clean


def main():
    """
    Main execution function.
    
    Loads data, performs feature filtering, and runs the optimized Lasso classifier.
    """
    print("Executing fast Lasso classification...")
    data = pd.read_csv(f'{cache_data_path}/app_train_v0.csv')
    
    missing_rates = data.isnull().sum() / len(data)
    delet_factor = missing_rates[missing_rates > 0.9].index.tolist()
    data = data.drop(delet_factor, axis=1)
    
    feature_importance_df, oof_preds, fold_scores = optimized_fast_LassoClassification(
        data, num_folds=5, output=True
    )
    
    print("\nAll processes completed!")
    print(f"Cross-validation predictions saved to: {cache_data_path}/lasso_cv_Preds_v0.csv")
    print(f"Model predictions saved to: {cache_data_path}/lasso_fast_v1.csv")


if __name__ == "__main__":
    main()
