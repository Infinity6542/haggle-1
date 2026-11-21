import pandas as pd
import numpy as np
from pandas.core.common import random_state
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV

path = "./train.csv"
training = pd.read_csv(path)
features = ["num_commits", "active_commit_days", "median_lines_per_commit", "lines_deleted_total", "lines_of_code"]
possible_features = training.columns
max_leaf_nodes_range = np.arange(2, 501)

class Model:
    def __init__(self, data):
        self.X = data[features]
        self.y = training.hours_spent
        self.train_X, self.val_X, self.train_y, self.val_y = train_test_split(self.X, self.y, random_state=1)
        self.prediction_values = None
        
class Trees(Model):
    def __init__(self, data, max_leaf_nodes):
        super().__init__(data)
        self.model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes)

    def train(self):
        self.model.fit(self.train_X, self.train_y)

    def _predict(self):
        if self.prediction_values is None:
            self.prediction_values = self.model.predict(self.val_X)
        return self.prediction_values

    def get_mae(self):
        return mean_absolute_error(self.val_y, self._predict())

    def get_mse(self):
        return mean_squared_error(self.val_y, self._predict())

class RandomForest(Model):
    def __init__(self, data, max_leaf_nodes):
        super().__init__(data)
        self.model = RandomForestRegressor(max_leaf_nodes=max_leaf_nodes)

    def train(self):
        self.model.fit(self.train_X, self.train_y)

    def _predict(self):
        if self.prediction_values is None:
            self.prediction_values = self.model.predict(self.val_X)
        return self.prediction_values

    def get_mae(self):
        return mean_absolute_error(self.val_y, self._predict())

    def get_mse(self):
        return mean_squared_error(self.val_y, self._predict())

print("===============================================")
# 7 best
for i in max_leaf_nodes_range:
    model = Trees(training, i)
    model.train()
    mae = model.get_mae()
    mse = model.get_mse()
    print(f"For {i} max leaf nodes, the MAE is {mae:.2f} and the MSE is {mse:.2f}")

print("===============================================")
# 36 best
for i in max_leaf_nodes_range:
    model = RandomForest(training, i)
    model.train()
    mae = model.get_mae()
    mse = model.get_mse()
    print(f"For {i} max leaf nodes, the MAE is {mae:.2f} and the MSE is {mse:.2f}")
