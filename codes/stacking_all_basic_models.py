import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
import gc
from sklearn.model_selection import KFold
from lightgbm import LGBMClassifier
from bayes_opt import BayesianOptimization

# -----------------------------------------------------------------------------
# Paths and I/O
# -----------------------------------------------------------------------------
# Base directories for data cache and figure output. These are used to load
# intermediate model predictions for stacking and to save output artifacts.
# Note: 'all_data_path' is defined but not used in this script; kept for parity.
all_data_path = "/data4/wangyifei_data/wyf_ust/data"
cache_data_path = "data"
png_path = "pngs"

# Load the preprocessed training+test table used for feature pruning and for
# extracting TARGET/IDs. This file is expected to contain both labeled rows
# (TARGET not null) and unlabeled rows (TARGET null) for final submission.
app_train = pd.read_csv(f'{cache_data_path}/app_train_v0.csv')

# -----------------------------------------------------------------------------
# Lightweight EDA helpers
# -----------------------------------------------------------------------------
def EDA_series(data):
    """
    Inspect a single pandas Series and compute simple descriptive statistics.

    Returns a Series with:
      - count: number of rows
      - missing_count / missing_rate: missingness stats
      - count_unique: number of unique values (by value_counts)
      - type: inferred as 'numeric', 'categorical', or 'binary' (<=2 unique)
      - For numeric columns only: max, min, mean, std
      - For numeric columns only: outlier_count / outlier_rate using |z| > 6

    Notes:
      * This function drops NaNs in-place on the provided Series object.
      * The 'binary' type overrides 'numeric'/'categorical' if unique<=2.
    """
    result = {}
    result['count'] = len(data)
    result['missing_count'] = data.isnull().sum()
    result['missing_rate'] = result['missing_count'] / result['count']
    result['count_unique'] = len(data.value_counts(normalize=True))

    # Drop missing values before type detection and numeric stats
    data.dropna(inplace=True)

    if data.dtype == 'object':
        result['type'] = 'categorical'
    else:
        result['type'] = 'numeric'
        result['max'] = data.max()
        result['min'] = data.min()
        result['mean'] = data.mean()
        result['std'] = data.std()

        # Very simple outlier detection via z-score threshold of 6
        zscore = (data - data.mean()) / data.std()
        result['outlier_count'] = (zscore.abs() > 6).sum()
        result['outlier_rate'] = result['outlier_count'] / result['count']

    if result['count_unique'] <= 2:
        result['type'] = 'binary'

    result = pd.Series(result)
    return result

def EDA_df(data):
    """
    Apply EDA_series to every column in a DataFrame and concatenate results.

    Returns a DataFrame with a fixed column ordering for readability.
    """
    result = []
    for column in data.columns.tolist():
        tmp = EDA_series(data[column])
        tmp.name = column
        result.append(tmp)

    result = pd.concat(result, axis=1).T
    columns_result = [
        'type','count','count_unique','max','min','mean','std',
        'missing_count','missing_rate','outlier_count','outlier_rate'
    ]
    result = result[columns_result]
    return result

# Run EDA and then drop the first three rows of the summary table (if any),
# which effectively removes metrics for the first three columns from further logic.
train_test = EDA_df(app_train)
train_test = train_test.iloc[3:, :]

# -----------------------------------------------------------------------------
# Column pruning based on missingness and uniqueness
# -----------------------------------------------------------------------------
delet_factor = []
for inx in train_test.index.tolist():
    if train_test.loc[inx]['missing_rate'] > 0.9:
        delet_factor.append(inx)
    if train_test.loc[inx]['count_unique'] <= 1:
        delet_factor.append(inx)

delet_factor = np.unique(delet_factor)

# Drop low-utility columns from the working table
app_train.drop(delet_factor, axis=1, inplace=True)

# -----------------------------------------------------------------------------
# Train/test split, target extraction, and standardization
# -----------------------------------------------------------------------------
# Separate labeled and unlabeled partitions based on TARGET nullness
train_data = app_train[app_train['TARGET'].notnull()]
test_data  = app_train[app_train['TARGET'].isnull()]

# Remove ID from train/test features (kept aside for test output)
train_data = train_data.drop(['SK_ID_CURR'], axis=1)
skid_test = test_data.pop('SK_ID_CURR')

# Extract target and strip TARGET from test features
target_train = train_data.pop('TARGET')
test_data = test_data.drop(['TARGET'], axis=1)

# Standardize (fit on training, transform both). Note: the original code fit
# twice; we preserve behavior for minimal change safety.
scaler = StandardScaler()
x_train_std = scaler.fit_transform(train_data)
x_test_std = scaler.fit_transform(test_data)
y_train = target_train

# -----------------------------------------------------------------------------
# Load base-model predictions to form stacking features
# -----------------------------------------------------------------------------
def load_stacking_data():
    """
    Load out-of-fold (OOF) predictions for training and point predictions for test
    from several base models (LASSO, SGD-Logistic, XGBoost, LightGBM).

    Returns:
      - stack_train: DataFrame with OOF probabilities per base model (train rows)
      - stack_test:  DataFrame with test probabilities per base model (test rows)
      - stack_target: Series with binary ground truth for training rows
    """
    # OOF predictions for stacking (aligned with training rows)
    lasso_cv   = pd.read_csv(f'{cache_data_path}/lasso_cv_Preds_v0.csv')
    sgd_lr_cv  = pd.read_csv(f'{cache_data_path}/lr_v0_CV_Preds.csv')
    xgb_cv     = pd.read_csv(f'{cache_data_path}/xgb_cv_Preds_v0.csv')
    lgbm_cv    = pd.read_csv(f'{cache_data_path}/lgb_cv_Preds_v0.csv')
    nn_cv    = pd.read_csv(f'{cache_data_path}/nn_cv_Preds_v0.csv')

    # Test-set predicted probabilities from each base learner
    lasso_test = pd.read_csv(f'{cache_data_path}/lasso_fast_v1.csv')['TARGET']
    sgd_lr_test= pd.read_csv(f'{cache_data_path}/lr_v0.csv')['TARGET']
    xgb_test   = pd.read_csv(f'{cache_data_path}/xgb_v0.csv')['TARGET']
    lgbm_test  = pd.read_csv(f'{cache_data_path}/lgb_v0.csv')['TARGET']
    nn_test  = pd.read_csv(f'{cache_data_path}/nn_v0.csv')['TARGET']

    # Assemble training and test matrices for the stacker
    stack_train  = pd.DataFrame(
        np.squeeze(np.stack([lasso_cv, sgd_lr_cv, xgb_cv, lgbm_cv, nn_cv], axis=1)),
        columns=['LASSO', 'SGD_LR', 'XGB', 'LGB', 'NN']
    )
    stack_target = target_train.copy()

    stack_test = pd.concat([lasso_test, sgd_lr_test, xgb_test, lgbm_test, nn_test], axis=1)
    stack_test.columns = ['LASSO', 'SGD_LR', 'XGB', 'LGB', 'NN']
    return stack_train, stack_test, stack_target

stack_train, stack_test, stack_target = load_stacking_data()

# -----------------------------------------------------------------------------
# Bayesian optimization objective for LightGBM stacker
# -----------------------------------------------------------------------------
def lgbm_stacker_optimization(
    learning_rate, n_estimators,
    num_leaves, max_depth, min_split_gain, min_child_weight,
    min_child_samples, subsample, colsample_bytree, reg_alpha, reg_lambda
):
    """
    Train a LightGBM classifier stacker via K-fold CV and return the AUC.

    Notes on params:
      * All parameters are now respected as provided by the optimizer.
      * Removed XGBoost-specific GPU parameters that LightGBM would ignore.
    """
    params = {
        'objective': 'binary',
        'boosting_type': 'gbdt',
        'learning_rate': float(learning_rate),
        'n_estimators': int(n_estimators),
        'n_jobs': 112,
        'num_leaves': int(round(num_leaves)),
        'max_depth': int(round(max_depth)),
        'min_split_gain': float(min_split_gain),
        'min_child_weight': float(min_child_weight),
        'min_child_samples': int(round(min_child_samples)),
        'subsample': float(subsample),
        'subsample_freq': 1,
        'colsample_bytree': float(colsample_bytree),
        'reg_alpha': float(reg_alpha),
        'reg_lambda': float(reg_lambda),
        'verbosity': -1,
        'random_state': 2025,
    }

    stratified_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=2025)

    cv_preds = np.zeros(stack_train.shape[0])
    for train_indices, cv_indices in stratified_cv.split(stack_train, stack_target):
        x_tr = stack_train.iloc[train_indices]
        y_tr = stack_target.iloc[train_indices]
        x_cv = stack_train.iloc[cv_indices]
        y_cv = stack_target.iloc[cv_indices]

        lgbm_clf = LGBMClassifier(**params)
        lgbm_clf.fit(
            x_tr, y_tr,
            eval_set=[(x_cv, y_cv)],
            eval_metric='auc'
        )

        cv_preds[cv_indices] = lgbm_clf.predict_proba(
            x_cv, num_iteration=lgbm_clf.best_iteration_
        )[:, 1]

    return roc_auc_score(stack_target, cv_preds)

# Define BayesianOptimization search space for the stacker
bopt_stacking = BayesianOptimization(
    lgbm_stacker_optimization,
    {
        'learning_rate': (0.001, 0.2),
        'n_estimators': (1000, 20000),
        'num_leaves': (2, 50),
        'max_depth': (2, 6),
        'min_split_gain': (0, 0.5),
        'min_child_weight': (1, 80),
        'min_child_samples': (5, 80),
        'subsample': (0.001, 1),
        'colsample_bytree': (0.2, 1),
        'reg_alpha': (0.00001, 0.3),
        'reg_lambda': (0.00001, 0.3)
    },
    random_state=2025
)

# Note: 'init_points' > 'n_iter' means the optimizer will run only init_points
# rounds (i.e., pure exploration). Preserved as-is.
bayesian_optimization = bopt_stacking.maximize(n_iter=20, init_points=50)

# Extract the best hyperparameters encountered during optimization
target_values = []
for result in bopt_stacking.res:
    target_values.append(result['target'])
    if result['target'] == max(target_values):
        best_params = result['params']

print("Best Hyperparameters obtained are:\n")
print(best_params)

# -----------------------------------------------------------------------------
# Final stacking model training with K-fold CV and feature importances
# -----------------------------------------------------------------------------
def Boosting(stack_train, stack_target, stack_test, num_folds, skid_test, stratified=False, output=False):
    """
    Train a LightGBM stacker using K-fold CV on the stacking features and
    optionally write the test predictions to disk.

    Args:
      stack_train  (DataFrame): OOF predictions of base models for training rows
      stack_target (Series):    Ground-truth labels for training rows
      stack_test   (DataFrame): Test predictions of base models
      num_folds    (int):       Number of CV folds
      skid_test    (Series):    IDs aligned with test rows for output
      stratified   (bool):      Unused flag, preserved for API parity
      output       (bool):      If True, save submission to {cache_data_path}/stacking.csv

    Returns:
      feature_importance_df (DataFrame): Feature importances per fold
      oof_preds             (ndarray):   OOF predicted probabilities for train
    """
    # Prepare train/test frames for CV; keep TARGET alongside features
    train_df = stack_train.copy()
    train_df['TARGET'] = stack_target
    test_df = stack_test.copy()

    # KFold is used (not StratifiedKFold). Random state fixed for reproducibility.
    folds = KFold(n_splits=num_folds, shuffle=True, random_state=1001)

    # Storage for OOF and test predictions as well as feature importances
    oof_preds = np.zeros(train_df.shape[0])
    sub_preds = np.zeros(test_df.shape[0])
    feature_importance_df = pd.DataFrame()

    # Features exclude various ID/target/index columns if present
    feats = [f for f in train_df.columns if f not in ['TARGET','SK_ID_CURR','SK_ID_BUREAU','SK_ID_PREV','index']]

    for n_fold, (train_idx, valid_idx) in enumerate(folds.split(train_df[feats], train_df['TARGET'])):
        train_x, train_y = train_df[feats].iloc[train_idx], train_df['TARGET'].iloc[train_idx]
        valid_x, valid_y = train_df[feats].iloc[valid_idx], train_df['TARGET'].iloc[valid_idx]

        # Pull learning rate and n_estimators from best_params if available;
        # otherwise fall back to the historical values.
        lr = float(best_params.get('learning_rate', 0.005))
        n_est = int(best_params.get('n_estimators', 10000))

        clf = LGBMClassifier(
            colsample_bytree=float(best_params['colsample_bytree']),
            max_depth=int(best_params['max_depth']),
            min_child_samples=int(best_params['min_child_samples']),
            min_child_weight=float(best_params['min_child_weight']),
            min_split_gain=float(best_params['min_split_gain']),
            reg_alpha=float(best_params['reg_alpha']),
            reg_lambda=float(best_params['reg_lambda']),
            subsample=float(best_params['subsample']),
            n_estimators=n_est,
            learning_rate=lr,
            num_leaves=int(best_params['num_leaves']),
            random_state=2025,
            n_jobs=32,
            boosting_type='gbdt',
            objective='binary',
            verbosity=-1
        )

        clf.fit(
            train_x, train_y,
            eval_set=[(train_x, train_y), (valid_x, valid_y)],
            eval_metric='auc'
        )

        oof_preds[valid_idx] = clf.predict_proba(
            valid_x, num_iteration=clf.best_iteration_
        )[:, 1]
        sub_preds += clf.predict_proba(
            test_df[feats], num_iteration=clf.best_iteration_
        )[:, 1] / folds.n_splits

        # Collect split-wise feature importances
        fold_importance_df = pd.DataFrame()
        fold_importance_df["feature"] = feats
        fold_importance_df["importance"] = clf.feature_importances_
        fold_importance_df["fold"] = n_fold + 1
        feature_importance_df = pd.concat([feature_importance_df, fold_importance_df], axis=0)

        print('Fold %2d AUC : %.6f' % (n_fold + 1, roc_auc_score(valid_y, oof_preds[valid_idx])))
        del clf, train_x, train_y, valid_x, valid_y
        gc.collect()

    print('Full AUC score %.6f' % roc_auc_score(train_df['TARGET'], oof_preds))

    # Optionally write the submission file (ID + predicted probability)
    if output:
        pd.DataFrame({'SK_ID_CURR': skid_test, 'TARGET': sub_preds}).to_csv(
            f'{cache_data_path}/stacking.csv', index=False
        )

    return feature_importance_df, oof_preds

st_feature_importance_df, st_oof_preds = Boosting(
    stack_train, stack_target, stack_test, 5, skid_test, output=True
)

# -----------------------------------------------------------------------------
# ROC curve plotting for the OOF predictions
# -----------------------------------------------------------------------------
train_df = app_train[app_train['TARGET'].notnull()]
fpr, tpr, thresh = roc_curve(train_df['TARGET'], st_oof_preds)
auc = roc_auc_score(train_df['TARGET'], st_oof_preds)

plt.plot(fpr, tpr, label="auc=" + str(auc))
plt.title('ROC curve')
plt.ylabel('True Positive Rate')
plt.xlabel('False Positive Rate')
plt.legend(loc=0)
plt.savefig(f"{png_path}/stacking_roc_curve.png")
plt.close()
