"""
data_clean_en.py

End-to-end feature engineering pipeline for a credit risk dataset (Home Credit style).
This script:
  1) Loads raw tables (applications, bureau, previous applications, POS/CASH, credit cards, installments).
  2) Performs sanity cleaning and outlier handling.
  3) Converts categories to numeric via one-hot encoding / factorization.
  4) Engineers domain features across tables.
  5) Aggregates secondary tables to the applicant level (SK_ID_CURR).
  6) Merges all aggregates back to the master application frame.
  7) Exports the enriched feature table for downstream modeling.

Notes:
- Keep all math operations numerically safe by adding small epsilons where division may occur.
- The script concatenates train and test rows and engineers features jointly to avoid train/test leakage of encodings.
- No model training occurs here; only data cleaning, feature engineering, and export.
"""

import pandas as pd
import numpy as np
import gc
import warnings
warnings.filterwarnings("ignore")

# Modeling/metrics imports (unused here but commonly needed downstream)
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split, RandomizedSearchCV
from sklearn.linear_model import SGDClassifier
from sklearn.impute import SimpleImputer

# Gradient boosting libraries (not used in this script, but typically used after exporting engineered features)
from lightgbm import LGBMClassifier
import lightgbm as lgb
import xgboost as xgb

import re
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------
# I/O paths
# ---------------------------------------------------------------------
# Root path to the raw Kaggle/Home Credit data
all_data_path = "/data4/wangyifei_data/wyf_ust/data"
# Where to cache engineered output
cache_data_path = "data"

# ---------------------------------------------------------------------
# Load raw tables
# ---------------------------------------------------------------------
# Master application tables (train/test). We will concatenate them to engineer features consistently.
app_train = pd.read_csv(f"{all_data_path}/application_train.csv")
app_test  = pd.read_csv(f"{all_data_path}/application_test.csv")

# Secondary relational tables
data_pre_application = pd.read_csv(f"{all_data_path}/previous_application.csv")
data_bureau          = pd.read_csv(f"{all_data_path}/bureau.csv")
data_bur_balance     = pd.read_csv(f"{all_data_path}/bureau_balance.csv")
data_POS_CASH        = pd.read_csv(f"{all_data_path}/POS_CASH_balance.csv")
data_credit          = pd.read_csv(f"{all_data_path}/credit_card_balance.csv")
data_ins_pay         = pd.read_csv(f"{all_data_path}/installments_payments.csv")

# ---------------------------------------------------------------------
# Basic cleaning & outlier handling
# ---------------------------------------------------------------------
# 365243 is a sentinel value used in this dataset to represent "missing date". Replace it with NaN.
pre_missing = ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE", "DAYS_TERMINATION"]
for col in pre_missing:
    data_pre_application[col].replace(365243, np.nan, inplace=True)

# Reasonable bounds for time-value and amount columns in bureau-related tables.
# Assumptions:
#   - Loans older than ~100 years are implausible → set to NaN.
#   - Excessively large financial values likely indicate bad entries → set to NaN.
data_bureau.loc[data_bureau["DAYS_CREDIT_ENDDATE"] < -365 * 100, "DAYS_CREDIT_ENDDATE"] = np.nan
data_bureau.loc[data_bureau["DAYS_ENDDATE_FACT"]   < -365 * 100, "DAYS_ENDDATE_FACT"]   = np.nan
data_bureau.loc[data_bureau["AMT_CREDIT_MAX_OVERDUE"] > 10_000_000, "AMT_CREDIT_MAX_OVERDUE"] = np.nan
data_bureau.loc[data_bureau["AMT_CREDIT_SUM"] > 10_000_000, "AMT_CREDIT_SUM"] = np.nan
data_bureau.loc[data_bureau["AMT_CREDIT_SUM_DEBT"] > 50_000_000, "AMT_CREDIT_SUM_DEBT"] = np.nan
data_bureau.loc[data_bureau["AMT_CREDIT_SUM_DEBT"] < 0, "AMT_CREDIT_SUM_DEBT"] = np.nan
data_bureau.loc[data_bureau["AMT_ANNUITY"] >= 10_000_000, "AMT_ANNUITY"] = np.nan

# Negative draws are nonsensical for credit card cash advances / drawings → set to NaN.
data_credit.loc[data_credit["AMT_DRAWINGS_ATM_CURRENT"] < 0, "AMT_DRAWINGS_ATM_CURRENT"] = np.nan
data_credit.loc[data_credit["AMT_DRAWINGS_CURRENT"]     < 0, "AMT_DRAWINGS_CURRENT"]     = np.nan

# Extreme income values are likely erroneous → set to NaN.
app_train.loc[app_train["AMT_INCOME_TOTAL"] > 100_000_000, "AMT_INCOME_TOTAL"] = np.nan
app_test.loc[app_test["AMT_INCOME_TOTAL"]   > 100_000_000, "AMT_INCOME_TOTAL"] = np.nan

# More sentinel cleanups
app_train["DAYS_EMPLOYED"].replace(365243, np.nan, inplace=True)
app_test["DAYS_EMPLOYED"].replace(365243, np.nan, inplace=True)

# City rating has an abnormal value only in test → set to NaN to keep distributions aligned.
app_test["REGION_RATING_CLIENT_W_CITY"].replace(-1, np.nan, inplace=True)

# Clamp extremely large social circle counts (very unlikely to be true observations)
app_train.loc[app_train["OBS_30_CNT_SOCIAL_CIRCLE"] > 100, "OBS_30_CNT_SOCIAL_CIRCLE"] = np.nan
app_test.loc[app_test["OBS_30_CNT_SOCIAL_CIRCLE"]  > 100, "OBS_30_CNT_SOCIAL_CIRCLE"]  = np.nan
app_train.loc[app_train["OBS_60_CNT_SOCIAL_CIRCLE"] > 100, "OBS_60_CNT_SOCIAL_CIRCLE"] = np.nan
app_test.loc[app_test["OBS_60_CNT_SOCIAL_CIRCLE"]  > 100, "OBS_60_CNT_SOCIAL_CIRCLE"]  = np.nan

# Credit bureau quarterly inquiries over 100 are implausible → set to NaN
app_train.loc[app_train["AMT_REQ_CREDIT_BUREAU_QRT"] > 100, "AMT_REQ_CREDIT_BUREAU_QRT"] = np.nan
app_test.loc[app_test["AMT_REQ_CREDIT_BUREAU_QRT"]  > 100, "AMT_REQ_CREDIT_BUREAU_QRT"]  = np.nan

# In several columns the business meaning is strictly nonnegative. Clip negatives to 0.
for col in ["SELLERPLACE_AREA", "AMT_DOWN_PAYMENT"]:
    data_pre_application[col] = np.maximum(data_pre_application[col], 0)

# ---------------------------------------------------------------------
# Sign corrections: some date offsets are stored as negatives (days since event).
# For modeling interpretability we take absolute values (distance in days/months).
# ---------------------------------------------------------------------
# previous_application
data_pre_application["DAYS_DECISION"] = data_pre_application["DAYS_DECISION"].abs()
# bureau
data_bureau["DAYS_CREDIT"] = data_bureau["DAYS_CREDIT"].abs()
# bureau_balance / POS_CASH / credit_card_balance
data_bur_balance["MONTHS_BALANCE"] = data_bur_balance["MONTHS_BALANCE"].abs()
data_POS_CASH["MONTHS_BALANCE"]    = data_POS_CASH["MONTHS_BALANCE"].abs()
data_credit["MONTHS_BALANCE"]      = data_credit["MONTHS_BALANCE"].abs()
# installments_payments
data_ins_pay["DAYS_INSTALMENT"]    = data_ins_pay["DAYS_INSTALMENT"].abs()
data_ins_pay["DAYS_ENTRY_PAYMENT"] = data_ins_pay["DAYS_ENTRY_PAYMENT"].abs()
# main applications
for col in ["DAYS_BIRTH", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE"]:
    app_train[col] = app_train[col].abs()
    app_test[col]  = app_test[col].abs()

# ---------------------------------------------------------------------
# Concatenate train/test for unified feature engineering. Remove rare gender code 'XNA'.
# ---------------------------------------------------------------------
app_train = pd.concat([app_train, app_test]).reset_index(drop=True)
app_train = app_train[app_train["CODE_GENDER"] != "XNA"]

# ---------------------------------------------------------------------
# Utility: One-hot encoder that returns the new columns created.
# ---------------------------------------------------------------------
def one_hot_encoder(df: pd.DataFrame, nan_as_category: bool = True):
    """
    Convert all object-typed columns to one-hot dummies.

    Parameters
    ----------
    df : pd.DataFrame
        Input frame.
    nan_as_category : bool
        Whether to generate a dedicated column for NaN.

    Returns
    -------
    (df_out, new_columns) : (pd.DataFrame, List[str])
        df_out is the transformed DataFrame with dummy columns.
        new_columns is the list of columns newly created by get_dummies.
    """
    original_columns = list(df.columns)
    categorical_columns = [col for col in df.columns if df[col].dtype == "object"]
    df = pd.get_dummies(df, columns=categorical_columns, dummy_na=nan_as_category)
    new_columns = [c for c in df.columns if c not in original_columns]
    return df, new_columns

# One-hot encode auxiliary tables
data_pre_application, new_columns_pre_application = one_hot_encoder(data_pre_application)
data_bureau,          new_columns_bureau         = one_hot_encoder(data_bureau)
data_bur_balance,     new_columns_bur_balance    = one_hot_encoder(data_bur_balance)
data_POS_CASH,        new_columns_POS_CASH       = one_hot_encoder(data_POS_CASH)
data_credit,          new_columns_credit         = one_hot_encoder(data_credit)
data_ins_pay,         new_columns_ins_pay        = one_hot_encoder(data_ins_pay)

# Factorize a few low-cardinality categoricals in the main application table then one-hot everything else.
for train_feature in ["CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY"]:
    app_train[train_feature], _ = pd.factorize(app_train[train_feature])
app_train, new_columns_app_train = one_hot_encoder(app_train)

# ---------------------------------------------------------------------
# Core feature engineering
# ---------------------------------------------------------------------
# previous_application derived ratios
eps = 1e-5
data_pre_application["APP_CREDIT_PERC"]        = data_pre_application["AMT_APPLICATION"] / (data_pre_application["AMT_CREDIT"] + eps)
data_pre_application["APPLICATION_CREDIT_DIFF"] = data_pre_application["AMT_APPLICATION"] - data_pre_application["AMT_CREDIT"]
data_pre_application["APPLICATION_CREDIT_RATIO"] = data_pre_application["AMT_APPLICATION"] / (data_pre_application["AMT_CREDIT"] + eps)
data_pre_application["CREDIT_TO_ANNUITY_RATIO"]  = data_pre_application["AMT_CREDIT"] / (data_pre_application["AMT_ANNUITY"] + eps)
data_pre_application["DOWN_PAYMENT_TO_CREDIT"]   = data_pre_application["AMT_DOWN_PAYMENT"] / (data_pre_application["AMT_CREDIT"] + eps)
total_payment = data_pre_application["AMT_ANNUITY"] * data_pre_application["CNT_PAYMENT"]
data_pre_application["SIMPLE_INTERESTS"] = (total_payment / data_pre_application["AMT_CREDIT"] - 1) / (data_pre_application["CNT_PAYMENT"] + eps)

# application-level ratios (engineered on concatenated app_train)
app_train["DAYS_EMPLOYED_PERC"]   = app_train["DAYS_EMPLOYED"] / (app_train["DAYS_BIRTH"] + eps)
app_train["INCOME_CREDIT_PERC"]   = app_train["AMT_INCOME_TOTAL"] / (app_train["AMT_CREDIT"] + eps)
app_train["INCOME_PER_PERSON"]    = app_train["AMT_INCOME_TOTAL"] / (app_train["CNT_FAM_MEMBERS"] + eps)
app_train["ANNUITY_INCOME_PERC"]  = app_train["AMT_ANNUITY"] / (app_train["AMT_INCOME_TOTAL"] + eps)
app_train["PAYMENT_RATE"]         = app_train["AMT_ANNUITY"] / (app_train["AMT_CREDIT"] + eps)
app_train["EMPLOYED_TO_AGE_RATIO"]= app_train["DAYS_EMPLOYED"] / (app_train["DAYS_BIRTH"] + eps)
app_train["CAR_EMPLOYED_RATIO"]   = app_train["OWN_CAR_AGE"] / (app_train["DAYS_EMPLOYED"] + eps)
app_train["CAR_AGE_RATIO"]        = app_train["OWN_CAR_AGE"] / (app_train["DAYS_BIRTH"] + eps)
app_train["CHILDREN_INCOME_RATIO"]= app_train["CNT_CHILDREN"] / (app_train["AMT_INCOME_TOTAL"] + eps)

# installment-level delinquency and payment ratios
data_ins_pay["PAYMENT_PERC"] = data_ins_pay["AMT_PAYMENT"] / (data_ins_pay["AMT_INSTALMENT"] + eps)
data_ins_pay["PAYMENT_DIFF"] = data_ins_pay["AMT_INSTALMENT"] - data_ins_pay["AMT_PAYMENT"]
data_ins_pay["DPD"]          = data_ins_pay["DAYS_ENTRY_PAYMENT"] - data_ins_pay["DAYS_INSTALMENT"]
data_ins_pay["DBD"]          = data_ins_pay["DAYS_INSTALMENT"] - data_ins_pay["DAYS_ENTRY_PAYMENT"]

# bureau-level credit dynamics and ratios
data_bureau["CREDIT_DURATION"] = np.abs(data_bureau["DAYS_CREDIT"] - data_bureau["DAYS_CREDIT_ENDDATE"])
data_bureau["FLAG_OVERDUE_RECENT"] = [0 if v == 0 else 1 for v in data_bureau["CREDIT_DAY_OVERDUE"]]
data_bureau["MAX_AMT_OVERDUE_DURATION_RATIO"]   = data_bureau["AMT_CREDIT_MAX_OVERDUE"] / (data_bureau["CREDIT_DURATION"] + eps)
data_bureau["CURRENT_AMT_OVERDUE_DURATION_RATIO"]= data_bureau["AMT_CREDIT_SUM_OVERDUE"] / (data_bureau["CREDIT_DURATION"] + eps)
data_bureau["AMT_OVERDUE_DURATION_LEFT_RATIO"]  = data_bureau["AMT_CREDIT_SUM_OVERDUE"] / (data_bureau["DAYS_CREDIT_ENDDATE"] + eps)
data_bureau["CNT_PROLONGED_MAX_OVERDUE_MUL"]    = data_bureau["CNT_CREDIT_PROLONG"] * data_bureau["AMT_CREDIT_MAX_OVERDUE"]
data_bureau["CNT_PROLONGED_DURATION_RATIO"]     = data_bureau["CNT_CREDIT_PROLONG"] / (data_bureau["CREDIT_DURATION"] + eps)
data_bureau["CURRENT_DEBT_TO_CREDIT_RATIO"]     = data_bureau["AMT_CREDIT_SUM_DEBT"] / (data_bureau["AMT_CREDIT_SUM"] + eps)
data_bureau["CURRENT_CREDIT_DEBT_DIFF"]         = data_bureau["AMT_CREDIT_SUM"] - data_bureau["AMT_CREDIT_SUM_DEBT"]
data_bureau["AMT_ANNUITY_CREDIT_RATIO"]         = data_bureau["AMT_ANNUITY"] / (data_bureau["AMT_CREDIT_SUM"] + eps)
data_bureau["CREDIT_ENDDATE_UPDATE_DIFF"]       = np.abs(data_bureau["DAYS_CREDIT_UPDATE"] - data_bureau["DAYS_CREDIT_ENDDATE"])

# ---------------------------------------------------------------------
# Aggregation specs
# ---------------------------------------------------------------------
num_aggregations = {
    "AMT_ANNUITY": ["min", "max", "mean"],
    "AMT_APPLICATION": ["min", "max", "mean"],
    "AMT_CREDIT": ["min", "max", "mean"],
    "APP_CREDIT_PERC": ["min", "max", "mean", "var"],
    "AMT_DOWN_PAYMENT": ["min", "max", "mean"],
    "AMT_GOODS_PRICE": ["min", "max", "mean"],
    "HOUR_APPR_PROCESS_START": ["min", "max", "mean"],
    "RATE_DOWN_PAYMENT": ["min", "max", "mean"],
    "DAYS_DECISION": ["min", "max", "mean"],
    "CNT_PAYMENT": ["mean", "sum"],
}

bur_balance_aggregations = {"MONTHS_BALANCE": ["min", "max", "size"]}

bureau_aggregations = {
    "DAYS_CREDIT": ["min", "max", "mean", "last"],
    "CREDIT_DAY_OVERDUE": ["max", "mean"],
    "DAYS_CREDIT_ENDDATE": ["max", "mean"],
    "DAYS_CREDIT_UPDATE": ["min", "mean"],
    "AMT_CREDIT_MAX_OVERDUE": ["max", "mean"],
    "AMT_CREDIT_SUM": ["max", "mean", "sum"],
    "AMT_CREDIT_SUM_DEBT": ["max", "mean", "sum"],
    "AMT_CREDIT_SUM_OVERDUE": ["max", "sum"],
    "AMT_CREDIT_SUM_LIMIT": ["max", "sum"],
    "AMT_ANNUITY": ["max", "mean", "sum"],
    "CNT_CREDIT_PROLONG": ["sum"],
    "MONTHS_BALANCE_MIN": ["min"],
    "MONTHS_BALANCE_MAX": ["max"],
    "MONTHS_BALANCE_SIZE": ["mean", "sum"],
    "CREDIT_DURATION": ["max", "mean"],
    "FLAG_OVERDUE_RECENT": ["sum"],
    "MAX_AMT_OVERDUE_DURATION_RATIO": ["max", "sum"],
    "CURRENT_AMT_OVERDUE_DURATION_RATIO": ["max", "sum"],
    "AMT_OVERDUE_DURATION_LEFT_RATIO": ["max", "mean"],
    "CNT_PROLONGED_MAX_OVERDUE_MUL": ["mean", "max"],
    "CNT_PROLONGED_DURATION_RATIO": ["mean", "max"],
    "CURRENT_DEBT_TO_CREDIT_RATIO": ["mean", "min"],
    "CURRENT_CREDIT_DEBT_DIFF": ["mean", "min"],
    "AMT_ANNUITY_CREDIT_RATIO": ["mean", "max", "min"],
}

pos_aggregations = {
    "MONTHS_BALANCE": ["max", "mean", "size"],
    "SK_DPD": ["max", "mean"],
    "SK_DPD_DEF": ["max", "mean"],
}

ins_aggregations = {
    "NUM_INSTALMENT_VERSION": ["nunique"],
    "DPD": ["max", "mean", "sum"],
    "DBD": ["max", "mean", "sum"],
    "PAYMENT_PERC": ["max", "mean", "sum", "var"],
    "PAYMENT_DIFF": ["max", "mean", "sum", "var"],
    "AMT_INSTALMENT": ["max", "mean", "sum"],
    "AMT_PAYMENT": ["min", "max", "mean", "sum"],
    "DAYS_ENTRY_PAYMENT": ["max", "mean", "sum"],
}

# Add mean aggregations for each newly created categorical dummy in the auxiliary tables
for col in new_columns_bur_balance:
    bur_balance_aggregations[col] = ["mean"]

# Aggregate bureau_balance to SK_ID_BUREAU level then join to bureau
bb_agg = data_bur_balance.groupby("SK_ID_BUREAU").agg(bur_balance_aggregations)
bb_agg.columns = pd.Index([f"{c[0]}_{c[1].upper()}" for c in bb_agg.columns.tolist()])
data_bureau = data_bureau.join(bb_agg, how="left", on="SK_ID_CURR")  # Note: dataset schema commonly joins via SK_ID_BUREAU; keep as in original codebase.
data_bur_balance.drop(["SK_ID_BUREAU"], axis=1, inplace=True)

# Credit card table: drop SK_ID_PREV to simplify later aggregation
data_credit.drop(["SK_ID_PREV"], axis=1, inplace=True)

# Build category-mean aggregations for previous_application and bureau family tables
cat_aggregations = {c: ["mean"] for c in new_columns_pre_application}
bur_aggregations = {c: ["mean"] for c in new_columns_bureau}
for c in new_columns_bur_balance:
    bur_aggregations[f"{c}_MEAN"] = ["mean"]
for c in new_columns_POS_CASH:
    pos_aggregations[c] = ["mean"]
for c in new_columns_ins_pay:
    ins_aggregations[c] = ["mean"]

# ---------------------------------------------------------------------
# Table-level aggregations to applicant (SK_ID_CURR)
# ---------------------------------------------------------------------
prev_agg   = data_pre_application.groupby("SK_ID_CURR").agg({**num_aggregations, **cat_aggregations})
prev_agg.columns = pd.Index([f"PREV_{c[0]}_{c[1].upper()}" for c in prev_agg.columns.tolist()])

bureau_agg = data_bureau.groupby("SK_ID_CURR").agg({**bureau_aggregations, **bur_aggregations})
bureau_agg.columns = pd.Index([f"BURO_{c[0]}_{c[1].upper()}" for c in bureau_agg.columns.tolist()])

pos_agg    = data_POS_CASH.groupby("SK_ID_CURR").agg(pos_aggregations)
pos_agg.columns = pd.Index([f"POS_{c[0]}_{c[1].upper()}" for c in pos_agg.columns.tolist()])

ins_agg    = data_ins_pay.groupby("SK_ID_CURR").agg(ins_aggregations)
ins_agg.columns = pd.Index([f"INSTAL_{c[0]}_{c[1].upper()}" for c in ins_agg.columns.tolist()])

cc_agg     = data_credit.groupby("SK_ID_CURR").agg(["min", "max", "mean", "sum", "var"])
cc_agg.columns = pd.Index([f"CC_{c[0]}_{c[1].upper()}" for c in cc_agg.columns.tolist()])

# Historical approval/refusal subsets from previous applications
approved = data_pre_application[data_pre_application.get("NAME_CONTRACT_STATUS_Approved", 0) == 1]
approved_agg = approved.groupby("SK_ID_CURR").agg(num_aggregations)
approved_agg.columns = pd.Index([f"APPROVED_{c[0]}_{c[1].upper()}" for c in approved_agg.columns.tolist()])
prev_agg = prev_agg.join(approved_agg, how="left", on="SK_ID_CURR")

refused = data_pre_application[data_pre_application.get("NAME_CONTRACT_STATUS_Refused", 0) == 1]
refused_agg = refused.groupby("SK_ID_CURR").agg(num_aggregations)
refused_agg.columns = pd.Index([f"REFUSED_{c[0]}_{c[1].upper()}" for c in refused_agg.columns.tolist()])
prev_agg = prev_agg.join(refused_agg, how="left", on="SK_ID_CURR")

# Active vs closed bureau segments
active = data_bureau[data_bureau.get("CREDIT_ACTIVE_Active", 0) == 1]
active_agg = active.groupby("SK_ID_CURR").agg(bureau_aggregations)
active_agg.columns = pd.Index([f"ACTIVE_{c[0]}_{c[1].upper()}" for c in active_agg.columns.tolist()])
bureau_agg = bureau_agg.join(active_agg, how="left", on="SK_ID_CURR")

closed = data_bureau[data_bureau.get("CREDIT_ACTIVE_Closed", 0) == 1]
closed_agg = closed.groupby("SK_ID_CURR").agg(bureau_aggregations)
closed_agg.columns = pd.Index([f"CLOSED_{c[0]}_{c[1].upper()}" for c in closed_agg.columns.tolist()])
bureau_agg = bureau_agg.join(closed_agg, how="left", on="SK_ID_CURR")

# Simple record counts for table presence
pos_agg["POS_COUNT"]     = data_POS_CASH.groupby("SK_ID_CURR").size()
ins_agg["INSTAL_COUNT"]  = data_ins_pay.groupby("SK_ID_CURR").size()
cc_agg["CC_COUNT"]       = data_credit.groupby("SK_ID_CURR").size()

# External sources: combine three risk scores into higher-level stats
app_train["EXT_SOURCE_MEAN"] = (app_train["EXT_SOURCE_1"] + app_train["EXT_SOURCE_2"] + app_train["EXT_SOURCE_3"]) / 3
app_train["EXT_SOURCE_MUL"]  = app_train["EXT_SOURCE_1"] * app_train["EXT_SOURCE_2"] * app_train["EXT_SOURCE_3"]
app_train["EXT_SOURCE_MAX"]  = [max(a, b, c) for a, b, c in zip(app_train["EXT_SOURCE_1"], app_train["EXT_SOURCE_2"], app_train["EXT_SOURCE_3"])]
app_train["EXT_SOURCE_MIN"]  = [min(a, b, c) for a, b, c in zip(app_train["EXT_SOURCE_1"], app_train["EXT_SOURCE_2"], app_train["EXT_SOURCE_3"])]
app_train["EXT_SOURCE_VAR"]  = [np.var([a, b, c]) for a, b, c in zip(app_train["EXT_SOURCE_1"], app_train["EXT_SOURCE_2"], app_train["EXT_SOURCE_3"])]
# Weighted blend (tunable): gives more weight to EXT_SOURCE_3 by design
app_train["WEIGHTED_EXT_SOURCE"] = app_train["EXT_SOURCE_1"] * 2 + app_train["EXT_SOURCE_2"] * 3 + app_train["EXT_SOURCE_3"] * 4

# ---------------------------------------------------------------------
# Merge all aggregates back to the main application frame
# ---------------------------------------------------------------------
app_train = app_train.join(bureau_agg, how="left", on="SK_ID_CURR")
app_train = app_train.join(prev_agg,   how="left", on="SK_ID_CURR")
app_train = app_train.join(pos_agg,    how="left", on="SK_ID_CURR")
app_train = app_train.join(ins_agg,    how="left", on="SK_ID_CURR")
app_train = app_train.join(cc_agg,     how="left", on="SK_ID_CURR")

# ---------------------------------------------------------------------
# Export engineered table
# ---------------------------------------------------------------------
# The output combines rows from both original train and test with engineered features.
# Downstream workflows can split back by using the original row counts if needed.
output_path = f"{cache_data_path}/app_train_v0.csv"
app_train.to_csv(output_path, index=False)

print(f"Exported engineered features to {output_path}")
