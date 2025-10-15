import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
import matplotlib.pyplot as plt
import seaborn as sns

# Define file paths
all_data_path = "/data4/wangyifei_data/wyf_ust/data"
cache_data_path = "data"
png_path = "pngs"

# Load the training data
app_train = pd.read_csv(f'{cache_data_path}/app_train_v0.csv') 

def EDA_series(data):
    """
    Perform Exploratory Data Analysis (EDA) on a single pandas Series.
    It computes metrics like missing rate, unique count, outlier rate, etc.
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
    Perform EDA across all columns of a dataframe.
    Returns a summary dataframe with descriptive statistics for each column.
    """
    result = []
    for column in data.columns.tolist():
        tmp = EDA_series(data[column])
        tmp.name = column
        result.append(tmp)
    result = pd.concat(result, axis=1).T
    columns_result = ['type', 'count', 'count_unique', 'max', 'min', 'mean', 'std',
                      'missing_count', 'missing_rate', 'outlier_count', 'outlier_rate']
    result = result[columns_result]
    return result

# Perform EDA on the training data
train_test = EDA_df(app_train)
train_test = train_test.iloc[3:, :]

# Remove columns with excessive missing values or low variance
delet_factor = []
for inx in train_test.index.tolist():
    if train_test.loc[inx]['missing_rate'] > 0.9:
        delet_factor.append(inx)
    if train_test.loc[inx]['count_unique'] <= 1:
        delet_factor.append(inx)

delet_factor = np.unique(delet_factor)
app_train.drop(delet_factor, axis=1, inplace=True)

# Split data into training and test sets
train_data = app_train[app_train['TARGET'].notnull()]
test_data = app_train[app_train['TARGET'].isnull()]

# Remove ID column from training and test sets
train_data = train_data.drop(['SK_ID_CURR'], axis=1)
skid_test = test_data.pop('SK_ID_CURR')

# Separate target labels from training data
target_train = train_data.pop('TARGET')
test_data = test_data.drop(['TARGET'], axis=1)

# Standardize (normalize) features
scaler = StandardScaler()
x_train_std = scaler.fit_transform(train_data)
x_test_std = scaler.fit_transform(test_data)
y_train = target_train

# Replace missing values with 0
x_train_std[np.isnan(x_train_std)] = 0
x_test_std[np.isnan(x_test_std)] = 0
x_train = x_train_std

# Define classifier parameters
params = {
    'loss': 'log_loss',
    'penalty': 'l2',
    'random_state': 2025,
    'class_weight': 'balanced',
    'n_jobs': 96
}
clf = SGDClassifier(**params)
hyperparams = {'alpha': np.logspace(-4, 2)}

# Define cross-validation and hyperparameter tuning configuration
base_model = clf
num_folds = 4
kfolds = StratifiedKFold(n_splits=5, shuffle=True, random_state=2025)
rscv = RandomizedSearchCV(clf, hyperparams, n_iter=30, scoring='roc_auc',
                          return_train_score=True, verbose=2, n_jobs=96)

# Run hyperparameter search
rscv.fit(x_train, y_train)
tuning_results = pd.DataFrame(rscv.cv_results_)

# Retrieve best model from RandomizedSearchCV
best_model = rscv.best_estimator_

# Sort results for plotting
cv_results = tuning_results.sort_values('param_alpha')

# Plot performance vs alpha parameter
plt.figure(figsize=(9, 6))
plt.plot(cv_results['param_alpha'], cv_results['mean_train_score'], label='Train Score')
plt.plot(cv_results['param_alpha'], cv_results['mean_test_score'], label='CV Score')
plt.title('Hyperparameter Alpha vs ROC-AUC Score')
plt.xlabel('Alpha')
plt.ylabel('ROC-AUC Score')
plt.legend()
plt.grid()
plt.xscale('log')
plt.savefig(f"{png_path}/hyper_para_lr_clf.png")

def tune_threshold(true_labels, predicted_probas):
    """
    Find the optimal classification threshold using Youden's J statistic
    (maximizes the difference between true positive rate and false positive rate).
    """
    fpr, tpr, threshold = roc_curve(true_labels, predicted_probas)
    j_stat = tpr - fpr
    index_for_best_threshold = np.argmax(j_stat)
    return threshold[index_for_best_threshold]

def proba_to_class(proba, threshold):
    """Convert probability predictions to binary class labels based on a threshold."""
    return np.where(proba >= threshold, 1, 0)

# Cross-validation loop for training and threshold tuning
cv_preds_probas = np.zeros(x_train.shape[0])
best_threshold_train = 0
for fold_number, (train_indices, val_indices) in enumerate(kfolds.split(x_train, y_train), 1):
    best_model.fit(x_train[train_indices], y_train[train_indices])
    train_preds_probas = best_model.predict_proba(x_train[train_indices])[:, 1]
    cv_preds_probas[val_indices] = best_model.predict_proba(x_train[val_indices])[:, 1]
    # Compute the optimal threshold for each fold
    best_threshold_train += tune_threshold(y_train[train_indices], train_preds_probas) / num_folds

# Convert probability predictions into final class labels
cv_preds_class = proba_to_class(cv_preds_probas, best_threshold_train)

# Retrain on full data using the best model and threshold
best_model.fit(x_train, y_train)
train_preds_probas = best_model.predict_proba(x_train)[:, 1]
test_preds_probas = best_model.predict_proba(x_test_std)[:, 1]
train_preds_class = proba_to_class(train_preds_probas, best_threshold_train)
test_preds_class = proba_to_class(test_preds_probas, best_threshold_train)
feat_imp = best_model.coef_[0]

# Plot ROC curve
fpr, tpr, thresh = roc_curve(y_train, cv_preds_probas)
auc = roc_auc_score(y_train, cv_preds_probas)
plt.plot(fpr, tpr, label=f"AUC = {auc}")
plt.title('ROC curve')
plt.ylabel('True Positive Rate')
plt.xlabel('False Positive Rate')
plt.legend(loc=0)

# Extract and plot top 40 most important features
top_feats_indices = np.argsort(feat_imp)[::-1][:40]
feat_importance_top = feat_imp[top_feats_indices]
column_names = train_data.columns[top_feats_indices]

plt.figure(figsize=(8, 10))
sns.barplot(x=feat_importance_top, y=list(range(40)), orient='h')
plt.yticks(list(range(40)), column_names)
plt.title('Logistic Regression Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.grid()
plt.savefig(f"{png_path}/lr_Features")

# Save prediction results to CSV files
pd.DataFrame({'SK_ID_CURR': skid_test, 'TARGET': test_preds_probas}).to_csv(
    f'{cache_data_path}/lr_v0.csv', index=False)
pd.DataFrame(cv_preds_probas).to_csv(
    f'{cache_data_path}/lr_v0_CV_Preds.csv', index=False)
