import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import os
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data.dataset import TensorDataset
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import pytorch_lightning as pl
import numpy as np
import matplotlib.pyplot as plt
from pytorch_lightning.loggers import TensorBoardLogger
import logging
from torchvision import transforms
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error
import xgboost as xgb

class XGBoosting_class():

    def data_split(self,x_data, y_data):
        part_training = 0.7
        len_train = int(np.size(x_data, 0) * part_training)
        x_train = x_data[0:len_train, :]
        y_train = y_data[0:len_train, :]
        x_test = x_data[len_train + 1::, :]
        y_test = y_data[len_train + 1::, :]

        x_train = x_train.astype('float32')
        y_train = y_train.astype('float32')
        x_test = x_test.astype('float32')
        y_test = y_test.astype('float32')
        return x_train, y_train, x_test, y_test

    def XGBmodel(self, num_estimators, learning_rate):
        model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=num_estimators,learning_rate = learning_rate,eval_metric = "rmse")
        return model

    def XGBmodel_fit(self,x_train, y_train, model):
        model.fit(x_train, y_train)

    def XGBmodel_eval(self,x_test, y_test, model):
        y_pred = model.predict(x_test)
        mse = mean_squared_error(y_test, y_pred)
        return y_pred, mse