# %% [markdown]
# # ESG Regression Project — Pandas & Scikit-Learn Template
# 
# This notebook is a **practical template** for your ESG score prediction project.  
# It covers exactly the steps in your outline:
# 
# 1. Load & inspect data (`pandas`)
# 2. Handle missing values (overview + `KNNImputer`)
# 3. Encode categorical variables (One‑Hot)
# 4. Scale numeric features (`RobustScaler`)
# 5. Descriptive analysis & correlations (Pearson & Spearman) — plots via **matplotlib**
# 6. Train/Test split
# 7. Random Forest Regressor (baseline)
# 8. Hyperparameter tuning (`GridSearchCV`)
# 9. Feature selection (`SelectKBest`) & Feature Importances
# 10. Evaluation with **R², RMSE, MAE**

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import RobustScaler
from sklearn.impute import KNNImputer
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression

pd.set_option("display.max_columns", 100)
# import numpy as np: Imports NumPy, a library for numerical operations, as np.
# import pandas as pd: Imports pandas, a library for data manipulation, as pd.
# import matplotlib.pyplot as plt: Imports matplotlib’s plotting functions as plt.
# from sklearn.model_selection import train_test_split, GridSearchCV: Imports tools to split data into train/test sets and to perform hyperparameter tuning.
# from sklearn.preprocessing import RobustScaler: Imports a scaler that makes numeric features less sensitive to outliers.
# from sklearn.impute import KNNImputer: Imports a tool to fill in missing values using K-nearest neighbors.
# from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error: Imports metrics to evaluate regression models.
# from sklearn.ensemble import RandomForestRegressor: Imports the Random Forest regression model.
# from sklearn.feature_selection import SelectKBest, f_regression: Imports tools to select the best features for regression.
# pd.set_option("display.max_columns", 100): Tells pandas to display up to 100 columns when showing dataframes, making it easier to view wide datasets.



# %% [markdown]
# ## 1) Load Data
# 
# - If you already have a CSV (e.g., `esg_data.csv`), set `CSV_PATH` and run.  
# - If not, run the synthetic generator to create a realistic sample resembling ESG + financials.

# %% [markdown]
# 

# %%
CSV_PATH = './company_esg_financial_dataset.csv'

if CSV_PATH:
    df = pd.read_csv(CSV_PATH)
else:
    df = None

df.head() if df is not None else None

# %%


# %%
import sys, site, platform, sklearn, pandas, matplotlib
print("Python:", sys.executable)
print("Platform:", platform.platform())
print("site.USER_BASE:", site.getusersitepackages())  # nên nằm trong /home/anh-viet-cao/snap/code/205/...

# %% [markdown]
# ## 2) Inspect basic structure

# %%
df.info()
# The command df.info() displays a concise summary of your DataFrame, including:
# The number of rows and columns.
# The column names and their data types.
# The number of non-null (non-missing) values in each column.
# The amount of memory used by the DataFrame.

# %%
df.describe(include='all').T.head(20)
# Here’s what each statistic means in the output of df.describe(include='all'):

# count: The number of non-missing (non-NaN) values in the column.
# unique: (Categorical/object columns only) The number of distinct values in the column.
# top: (Categorical/object columns only) The most frequent value (mode) in the column.
# freq: (Categorical/object columns only) How many times the most frequent value (top) appears.
# mean: (Numeric columns only) The average value of the column.
# std: (Numeric columns only) The standard deviation, showing how spread out the values are.
# min: (Numeric columns only) The smallest value in the column.
# 25%: (Numeric columns only) The 25th percentile (first quartile); 25% of values are below this.
# 50%: (Numeric columns only) The median (middle value); 50% of values are below this.
# 75%: (Numeric columns only) The 75th percentile (third quartile); 75% of values are below this.
# max: (Numeric columns only) The largest value in the column.

# %% [markdown]
# ## 3) Missing values overview

# %%
df.isnull().sum().sort_values(ascending=False).head(20)
# This command shows you which columns in your DataFrame have the most missing values (NaNs).

# df.isnull(): Returns a DataFrame of the same shape as df, with True for missing values and False otherwise.
# .sum(): Sums up the True values (i.e., counts the number of missing values) for each column.
# .sort_values(ascending=False): Sorts the columns so that those with the most missing values appear first.
# .head(20): Displays only the top 20 columns with the most missing values.

# %% [markdown]
# ## 4) Groupby example — average ESG by Sector

# %%
df.groupby("Sector")["ESG_Score"].mean().sort_values(ascending=False).head(10)

# %% [markdown]
# ## 5) Plots (matplotlib only)

# %%
import matplotlib.pyplot as plt

plt.figure()
plt.hist(df["ESG_Score"].dropna(), bins=30)
plt.title("Distribution of ESG_Score")
plt.xlabel("ESG_Score")
plt.ylabel("Count")
plt.show()

# %%
sample = df.sample(min(len(df), 1000), random_state=42)
plt.figure()
plt.scatter(sample["REVENUES"], sample["ESG_Score"], s=10)
plt.title("ESG_Score vs REVENUES")
plt.xlabel("REVENUES")
plt.ylabel("ESG_Score")
plt.show()

# %%
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
corr_pearson = df[num_cols].corr(method="pearson")
corr_spearman = df[num_cols].corr(method="spearman")

def plot_corr(corr, title):
    plt.figure(figsize=(8,6))
    plt.imshow(corr, interpolation='nearest')
    plt.title(title)
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
    plt.yticks(range(len(corr.index)), corr.index, fontsize=8)
    plt.colorbar()
    plt.tight_layout()
    plt.show()

plot_corr(corr_pearson, "Pearson Correlation (numeric only)")
plot_corr(corr_spearman, "Spearman Correlation (numeric only)")

# %% [markdown]
# ## 6) Preprocessing + Train/Test split
# - One‑Hot encode `Sector` with pandas
# - KNNImputer for missing numeric values
# - RobustScaler for numeric scaling

# %%
from sklearn.impute import KNNImputer
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split

target = "ESG_Score"
feature_cols = [c for c in df.columns if c != target]

X = df[feature_cols].copy()
y = df[target].copy()

cat_cols = ["Sector"]
X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=False)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42
)

num_cols_encoded = [c for c in X_train.columns if X_train[c].dtype != 'uint8']

imputer = KNNImputer(n_neighbors=5)
scaler = RobustScaler()

X_train_num = imputer.fit_transform(X_train[num_cols_encoded])
X_train_num = scaler.fit_transform(X_train_num)

X_test_num = imputer.transform(X_test[num_cols_encoded])
X_test_num = scaler.transform(X_test_num)

X_train_proc = X_train.copy()
X_test_proc = X_test.copy()
X_train_proc[num_cols_encoded] = X_train_num
X_test_proc[num_cols_encoded] = X_test_num

X_train_proc.head()

# %% [markdown]
# ## 7) Baseline RandomForestRegressor

# %%
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
rf.fit(X_train_proc, y_train)

pred_train = rf.predict(X_train_proc)
pred_test = rf.predict(X_test_proc)

def rmse(y_true, y_pred):
    return mean_squared_error(y_true, y_pred, squared=False)

print("Baseline RF — Train: R2=%.3f RMSE=%.3f MAE=%.3f" % (
    r2_score(y_train, pred_train), rmse(y_train, pred_train), mean_absolute_error(y_train, pred_train)
))
print("Baseline RF — Test : R2=%.3f RMSE=%.3f MAE=%.3f" % (
    r2_score(y_test, pred_test), rmse(y_test, pred_test), mean_absolute_error(y_test, pred_test)
))

# %% [markdown]
# ## 8) Hyperparameter Tuning — GridSearchCV

# %%
from sklearn.model_selection import GridSearchCV

param_grid = {
    "n_estimators": [200, 400],
    "max_depth": [None, 10, 20],
    "max_features": ["sqrt", "log2", 0.5]
}

rf_gs = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    scoring="neg_root_mean_squared_error",
    cv=3,
    n_jobs=-1,
    verbose=1
)
rf_gs.fit(X_train_proc, y_train)
best_rf = rf_gs.best_estimator_
print("Best Params:", rf_gs.best_params_)

pred_test_best = best_rf.predict(X_test_proc)
print("Tuned RF — Test : R2=%.3f RMSE=%.3f MAE=%.3f" % (
    r2_score(y_test, pred_test_best),
    mean_squared_error(y_test, pred_test_best, squared=False),
    mean_absolute_error(y_test, pred_test_best)
))

# %% [markdown]
# ## 9) Feature Selection — SelectKBest + RF

# %%
from sklearn.feature_selection import SelectKBest, f_regression

selector = SelectKBest(score_func=f_regression, k=10)
X_train_k = selector.fit_transform(X_train_proc, y_train)
X_test_k = selector.transform(X_test_proc)

support = selector.get_support()
selected_features = X_train_proc.columns[support]
feature_scores = pd.Series(selector.scores_, index=X_train_proc.columns).sort_values(ascending=False)

print("Top 15 features by SelectKBest (F-stat):")
display(feature_scores.head(15))

rf_k = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
rf_k.fit(X_train_k, y_train)
pred_test_k = rf_k.predict(X_test_k)
print("RF (Top-K) — Test : R2=%.3f RMSE=%.3f MAE=%.3f" % (
    r2_score(y_test, pred_test_k),
    mean_squared_error(y_test, pred_test_k, squared=False),
    mean_absolute_error(y_test, pred_test_k)
))

# %% [markdown]
# ## 10) Feature Importances (Random Forest)

# %%
import matplotlib.pyplot as plt
importances = pd.Series(best_rf.feature_importances_, index=X_train_proc.columns)
top_imp = importances.sort_values(ascending=False).head(15)

plt.figure(figsize=(8,6))
plt.barh(top_imp.index[::-1], top_imp.values[::-1])
plt.title("Top 15 Feature Importances (Best RF)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

top_imp


