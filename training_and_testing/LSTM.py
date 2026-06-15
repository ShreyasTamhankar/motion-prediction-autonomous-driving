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
import sys

'''from dataPreparation import data_Prepare
obj_data_LSTM = data_Prepare()'''

class LSTM_Model():

    def call_device(self):
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        return device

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

    def loader(self, train_dataset, test_dataset, batch_size):
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        return train_loader, test_loader

    def train_one_epoch(self,device, model, train_loader, loss_function, epoch, optimizer):
        model.train(True)
        print(f'Epoch: {epoch + 1}')
        running_loss = 0.0

        for batch_index, batch in enumerate(train_loader):
            x_batch, y_batch = batch[0].to(device), batch[1].to(device)

            output = model(x_batch)
            # print(output.shape)
            # print(y_batch.shape)
            loss = loss_function(output, y_batch)

            running_loss += loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if batch_index % 100 == 99:  # print every 100 batch
                avg_loss_across_batches = running_loss / 100
                print('Batch {}, Loss: {:.6f}'.format(batch_index + 1, avg_loss_across_batches))
                running_loss = 0.0

        print()

    def validate_one_epoch(self,device, model, test_loader, loss_function):
        model.train(False)
        running_loss = 0.0

        for batch_index, batch in enumerate(test_loader):
            x_batch, y_batch = batch[0].to(device), batch[1].to(device)

            with torch.no_grad():
                output = model(x_batch)
                loss = loss_function(output, y_batch)
                running_loss += loss

        avg_loss_across_batches = running_loss / len(test_loader)

        # print('Val Loss: (0:6f)'.format(avg_loss_across_batches))
        print(avg_loss_across_batches)

    def evaluate_model(self,device, x_test, y_test, model,loss_function):
        model.eval()  # Set the model to evaluation mode
        with torch.no_grad():
            x_test_tensor = torch.Tensor(x_test).to(device)  # Convert x_train to a PyTorch tensor
            predicted = model(x_test_tensor).cpu().numpy()

        predicted = torch.Tensor(predicted)
        y_test = torch.Tensor(y_test)
        eval_loss = loss_function(predicted, y_test)

        return predicted, eval_loss

    def loader_enumerate(self, device, train_loader):
        for batch_index, batch in enumerate(train_loader):
            x_batch, y_batch = batch[0].to(device), batch[1].to(device)

        for _, batch in enumerate(train_loader):
            x_batch, y_batch = batch[0].to(device), batch[1].to(device)
            break

class LSTM(nn.Module):

    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)  # Output has 20 features

    def forward(self, x):
        batch_size = x.size(0)

        # Initialize h0 and c0 with the correct dimensions
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)

        out, _ = self.lstm(x, (h0, c0))

        # Remove the index [:, -1, :] as it's not needed if you want the final output
        out = self.fc(out[:, -1, :])  # Output shape (batch_size, output_size)

        return out


class recording_dataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]