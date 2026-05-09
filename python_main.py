# Converted from Jupyter Notebook: football-player-current-values-prediction (1).ipynb

# Markdown cells are preserved as comments.



# %% [markdown]

# # Read Data



# %%

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns



# %%

df = pd.read_csv("/kaggle/input/football-players-transfer-fee-prediction-dataset/final_data.csv")
df.head()



# %%

df.shape



# %%

df.isnull().sum()



# %%

df.describe()



# %%

df[df.duplicated()]



# %%

df.describe(include="object")



# %% [markdown]

# We will drop ['player', 'team', 'name','position'] since it does not affect with the prediction.



# %%

cat_col=[]
for col  in df.columns:
    if(df[col].dtypes=='object'):
        cat_col.append(col)
print(f"There are total {len(cat_col)} categorical columns in datset")
print(cat_col)



# %%

df = df.drop(columns=['player', 'team', 'name','position'])
df



# %% [markdown]

# # Exploratory Data Analysis



# %%

sns.countplot(x="position_encoded",data=df,order=df["position_encoded"].value_counts().index)



# %% [markdown]





# %%

sns.barplot(x="age",y='current_value',estimator=np.mean,data=df)
plt.xticks(rotation=70)
plt.show()



# %%

sns.barplot(x="height",y='current_value',estimator=np.mean,data=df)
plt.xticks(rotation=70)
plt.show()



# %% [markdown]

# There are several age and height data that is not rounded up



# %%

df['age'] = df['age'].round(decimals = 0)
df['height'] = df['height'].round(decimals = 0)



# %% [markdown]

# ### Correlation



# %%

correlation = df.corr()



# %%

plt.figure(figsize=(12,12))
sns.heatmap(correlation, annot=True, cmap="viridis")
plt.show()



# %%

corr= df.corr()['current_value'][:]
a=abs(corr).sort_values(ascending=False)
a



# %% [markdown]

# # Data Preparation



# %%

df_prep = df.copy()



# %%

# Train test split
from sklearn.model_selection import train_test_split

y = df_prep["current_value"].copy()
X = df_prep.drop(columns=["current_value"]).copy()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)



# %%

print(X_train.shape)
print(X_test.shape)



# %% [markdown]

# # Modelling



# %%

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn.linear_model import ElasticNet
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import ShuffleSplit
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline



# %%

pipelines = []
pipelines.append(('LinearRegression', Pipeline([('LR',LinearRegression())])))
pipelines.append(('Lasso', Pipeline([('LASSO', Lasso())])))
pipelines.append(('ElasticNet', Pipeline([('EN', ElasticNet())])))
pipelines.append(('DecisionTreeRegressor', Pipeline([('CART', DecisionTreeRegressor())])))
pipelines.append(('RandomForestRegressor', Pipeline([('RF', RandomForestRegressor())])))
pipelines.append(('GradientBoostingRegressor', Pipeline([('GBM', GradientBoostingRegressor())])))

results = []
names = []
for name, model in pipelines:
    kfold = KFold(n_splits=10, random_state=9, shuffle = True)
    cv_results = cross_val_score(model, X_train, y_train, cv=kfold, scoring='neg_mean_absolute_error')
    results.append(cv_results)
    names.append(name)
    msg = "%s: %f (%f)" % (name, cv_results.mean(), cv_results.std())
    print(msg)



# %% [markdown]

# ### Fitting



# %%

rf = RandomForestRegressor()
rf.fit(X_train, y_train)



# %%

from sklearn.metrics import mean_absolute_error



# %%

predictions = rf.predict(X_test)
print (mean_absolute_error(y_test, predictions))



# %%

from sklearn.metrics import r2_score
r2_squared_score = r2_score(y_test, predictions)
print(f"R2 score with RandomForestRegressor is: {r2_squared_score}")



# %% [markdown]

# With RandomForestRegressor:
# MAE = 1015594.107
# R2 = 0.90



# %%

data_tuples = list(zip(y_test, predictions))
data_tuples

predicts  = pd.DataFrame(data_tuples, columns = ['current_value', 'predsvalue'])

df_out = pd.DataFrame(X_test).reset_index()
df_out = pd.merge(df_out, predicts,how = 'left', left_index = True, right_index = True)



# %%

df_out.head()



# %% [markdown]

# # Feature Importance



# %%

df_fi = pd.DataFrame(zip(X_train.columns, rf.feature_importances_), columns = ["Features", "Importance"])
df_fi.sort_values(by="Importance", ascending=False)

