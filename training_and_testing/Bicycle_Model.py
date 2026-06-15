import pytorch_lightning as pl
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, random_split
#from utils import build_module
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

class Bicycle_Model_():
    def forward(self,concatenated_df):
        xpos = np.array(concatenated_df[['xCenter']])
        ypos = np.array(concatenated_df[['yCenter']])
        xvel = np.array(concatenated_df[['xVelocity']])
        yvel = np.array(concatenated_df[['yVelocity']])
        vel = np.sqrt(xvel ** 2 + yvel ** 2)
        heading = np.array(concatenated_df[['heading']])
        heading = np.radians(heading)

        xpred = []  # Initialize xpred as an empty list
        ypred = []  # Initialize ypred as an empty list

        for T_s in range(1, 11):
            xpred1 = []  # Initialize xpred1 as an empty list
            ypred1 = []  # Initialize ypred1 as an empty list

            for t in range(1, 11):
                xpred_t = xpos + (vel * np.cos(heading)) * T_s * t
                ypred_t = ypos + (vel * np.sin(heading)) * T_s * t

                xpred_tensor = torch.tensor(xpred_t, dtype=torch.float32)
                ypred_tensor = torch.tensor(ypred_t, dtype=torch.float32)

                xpred_squeezed = xpred_tensor.unsqueeze(1)
                ypred_squeezed = ypred_tensor.unsqueeze(1)

                xpred1.append(xpred_squeezed)
                ypred1.append(ypred_squeezed)

            # Concatenate the predicted positions along the time dimension
            xpred1 = torch.cat(xpred1, dim=1)
            ypred1 = torch.cat(ypred1, dim=1)

            xpred.append(xpred1)
            ypred.append(ypred1)

        # Concatenate the predicted positions along the time dimension for all T_s values
        xpred = torch.cat(xpred, dim=1)
        ypred = torch.cat(ypred, dim=1)

        xpos = xpos.reshape(-1, 1)
        ypos = ypos.reshape(-1, 1)

        return xpred, ypred, xpos, ypos

    def loss_fun(self,xpred1, ypred1, xpos, ypos):
        xpred = xpred1[:, 0].float()
        ypred = ypred1[:, 0].float()
        xpos = torch.tensor(xpos).float()
        ypos = torch.tensor(ypos).float()
        xloss = F.mse_loss(xpred, xpos)
        yloss = F.mse_loss(ypred, ypos)

        return xloss, yloss
    def loss_norm(self,x_pred,y_pred,x_norm_ground,y_norm_ground,x_max, x_min, y_max,y_min):

        x_pred = x_pred[:, 0:1]
        y_pred = y_pred[:, 0:1]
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

