import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from math import sqrt
from sklearn.model_selection import GridSearchCV

CSV_PATH = "Dataset/unversity_admission"
OUTPUT_PATH = 'university_output'

# loading the dataset
df = pd.read_csv(CSV_PATH)
print(df.head())
print(f"Number of rows: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")
# print(df.tail(10))
# print(df.info())
# sns.heatmap(df.isnull(), cmap="YlOrRd")
# plt.show()

# Calculating the average, minimum and maximum chances of admission using two different techniques
# technique 1
# metrics = df['Chance of Admit'].aggregate(['mean', 'min', 'max', 'std'])
# print(metrics)

# technique 2
summary = df['Chance of Admit'].describe()
# print(summary)
# Filter out just the metrics you requested
requested_stats = summary[['mean', 'min', 'max', 'std']]
print(requested_stats)

# Let's add a fourth variable "SOP" as the size
fig = px.scatter(df, x = "GRE Score", y = "Chance of Admit", color = "University Rating", size= 'SOP')
fig.show()
sns.pairplot(df)
plt.show()

plt.figure(figsize = (8, 6))
sns.heatmap(df.corr(), annot=True, cmap="YlOrRd")
plt.show()

# Preprocessing of model
y = df['Chance of Admit']
df = df.drop(['Chance of Admit'], axis = 1)
X = df
print(X.shape)
print(y.shape)

# training and testing split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)
print(X_train.shape)
print(X_test.shape)

# Modifying  the SOP column to make the bubble size variations more prominent
df['SOP'] = df['SOP'] ** 2
fig = px.scatter(df, x = "GRE Score", y = "SOP", color = "University Rating", size= 'SOP')
fig.show()

# Train an XGBoost regressor model
model = xgb.XGBRegressor(objective='reg:squarederror', learning_rate= 0.1, max_depth= 6, n_estimators= 100)
model.fit(X_train, y_train)
print(model)


# predict the score of the trained model using the testing dataset
result = model.score(X_train, y_train)
print("Accuracy: {}".format(result))

# make predictions on the test data
y_predict = model.predict(X_test)
print(y_test)
print(y_predict)

# predicting
k = X_test.shape[1]
n = len(X_test)
RMSE = float(format(np.sqrt(mean_squared_error(y_test, y_predict)),'.3f'))
MSE = mean_squared_error(y_test, y_predict)
MAE = mean_absolute_error(y_test, y_predict)
r2 = r2_score(y_test, y_predict)

print('RMSE =',RMSE, '\nMSE =',MSE, '\nMAE =',MAE, '\nR2 =', r2)

# hyperparameter optimization using gridsearch
parameters_grid = { 'max_depth': [3, 6, 10],
                   'learning_rate': [0.01, 0.05, 0.1],
                   'n_estimators': [100, 500, 1000],
                   'colsample_bytree': [0.3, 0.7]}
model = xgb.XGBRegressor()
# Note i used the "neg_mean_squared_error" since GridSearchCV() ranks all the algorithms (estimators)
# and specifies which one is the best. i am trying to minimize the error.
xgb_gridsearch = GridSearchCV(estimator = model,
                              param_grid = parameters_grid,
                              scoring = 'neg_mean_squared_error',
                              cv = 5,
                              verbose = 5)

xgb_gridsearch.fit(X_train, y_train)
print(xgb_gridsearch.best_params_)
print(xgb_gridsearch.best_estimator_)

y_predict = xgb_gridsearch.predict(X_test)
k_1 = X_test.shape[1]
n_1 = len(X_test)
RMSE = float(format(np.sqrt(mean_squared_error(y_test, y_predict)),'.3f'))
MSE = mean_squared_error(y_test, y_predict)
MAE = mean_absolute_error(y_test, y_predict)
r2 = r2_score(y_test, y_predict)

print('RMSE =',RMSE, '\nMSE =',MSE, '\nMAE =',MAE, '\nR2 =', r2)

# Define the grid of hyperparameters to search

# you can choose which booster you'd like to choose:
# Two options are available: gbtree, gblinear
# gbtree uses tree based models while gblinear uses linear functions
# grid = {
#     'n_estimators': [100, 500, 700],
#     'max_depth': [2, 3, 5],
#     'learning_rate': [0.1, 0.5, 1],
#     'min_child_weight': [1, 2, 3]
#             }
# model = xgb.XGBRegressor()
#
# # Set up the random search
# random_cv = RandomizedSearchCV(estimator = model,
#                                param_distributions = grid,
#                                cv = 5,
#                                n_iter = 50,
#                                scoring = 'neg_mean_absolute_error',
#                                verbose = 5,
#                                return_train_score = True)
# random_cv.fit(X_train, y_train)
#
# random_cv.best_estimator_

# Bayesian optimization overcomes the drawbacks of random search algorithms by exploring search spaces in a more efficient manner.
# If a region in the search space appears to be promising (i.e.: resulted in a small error), this region should be explored more which increases the chances of achieving better performance!
# You will need to specify the parameters search space.

# search_space = {
#     "learning_rate": (0.01, 1.0, "log-uniform"),
#     "max_depth": (1, 50),
#     "n_estimators": (5, 500),
# }

# xgb_bayes_search = BayesSearchCV(model,
#                                search_space,
#                                n_iter = 50,
#                                scoring = 'neg_mean_absolute_error',
#                                cv = 5)
# result = xgb_bayes_search.fit(X_train, y_train)
# y_predict = xgb_bayes_search.predict(X_test)