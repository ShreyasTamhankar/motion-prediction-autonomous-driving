from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, random_split
#from utils import build_module
import matplotlib.pyplot as plt
import numpy as np
import torch

class Constant_Acceleration():
    def __init__(self,future_sequence_length):                              #sequence_length, past_sequence_length,
        super().__init__()
        self.future_sequence_length = future_sequence_length
        #self.past_sequence_length = past_sequence_length
        #self.sequence_length = sequence_length
        self.layers = nn.Identity()
    def forward(self, x):
        positions = np.array(x[['xCenter', 'yCenter']])
        velocities = np.array(x[['xVelocity', 'yVelocity']])
        accelerations = np.array(x[['xAcceleration', 'yAcceleration']])
        predictions = []

        for t in range(1, self.future_sequence_length + 1):
            positions = positions + (t / 25) * velocities + 0.5 * (t / 25) ** 2 * accelerations
            velocities = velocities + accelerations
            positions_tensor = torch.tensor(positions, dtype=torch.float32)
            positions_squeezed = positions_tensor.unsqueeze(1)
            predictions.append(positions_squeezed)

        # Concatenate the predicted positions along the time dimension
        predictions = torch.cat(predictions, dim=1)
        X_center = np.array(x[['xCenter']])
        Y_center = np.array(x[['yCenter']])
        X_center = X_center.reshape(-1, 1)
        Y_center = Y_center.reshape(-1, 1)
        return predictions, X_center, Y_center

    def trim(self, X):
        pred = X[:,0:1,:]
        return pred
    def loss_function(self, y, y_hat):
        # TODO: Here we select columns of the data. If you change your dataset/features, you should change this as well.
        positions_y = np.array(y[['xCenter','yCenter']])
        positions_y_hat = y_hat[:, 0, :]
        #print(positions_y.shape)
        #print(positions_y_hat.shape)
        # velocities_y = y[:, :, 9:11]
        # velocities_y_hat = y_hat[:, :, 9:11]
        Ground_Truth = positions_y
        Prection_values = positions_y_hat
        positions_y = torch.tensor(positions_y).float()
        positions_y_hat = torch.tensor(positions_y_hat).float()
        loss_tensor = F.mse_loss(positions_y, positions_y_hat)
        loss = round(loss_tensor.item(),5)                  #to get MSE in integer
        return loss, Ground_Truth, Prection_values

    def loss_norm(self,pred,x_norm_ground,y_norm_ground,x_max, x_min, y_max,y_min):
        x_pred = np.array(pred[:, 0, 0])
        y_pred = np.array(pred[:, 0, 1])

        #x_pred = x_pred[:, 0:1]
        #y_pred = y_pred[:, 0:1]

        x_pred = x_pred.reshape(-1, 1)
        y_pred = y_pred.reshape(-1, 1)



        x_norm_pred = (x_pred - x_min) / (x_max - x_min)
        y_norm_pred = (y_pred - y_min) / (y_max - y_min)
        x_norm_pred = np.array(x_norm_pred)
        y_norm_pred = np.array(y_norm_pred)

        loss_x = np.mean((x_norm_ground - x_norm_pred) ** 2)
        loss_y = np.mean((y_norm_ground - y_norm_pred) ** 2)
        return loss_x,loss_y,x_norm_pred,y_norm_pred

    def Min_Max(self,data_phy):
        ground_truth = np.array(data_phy)
        X_center = ground_truth[:, 4]
        Y_center = ground_truth[:, 5]
        x_max = np.max(X_center)
        x_min = np.min(X_center)
        y_max = np.max(Y_center)
        y_min = np.min(Y_center)
        return x_max, x_min, y_max,y_min
