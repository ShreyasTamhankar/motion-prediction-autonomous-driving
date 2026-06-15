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
class MLP_class():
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

    def call_device(self):
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        return device

    def loader(self, train_dataset, test_dataset, batch_size):
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        return train_loader, test_loader

    def train_one_epoch(self, device, model, train_loader, loss_function, epoch, optimizer):
        model.train(True)
        print(f'Epoch: {epoch + 1}')
        running_loss = 0.0

        for batch_index, batch in enumerate(train_loader):
            x_batch, y_batch = batch[0].to(device), batch[1].to(device)

            output = model(x_batch)
            loss = loss_function(output, y_batch)
            running_loss += loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if batch_index % 100 == 99:  # print every 100 batch
                avg_loss_across_batches = running_loss / 100
                print('Batch {}, Loss: {:.3f}'.format(batch_index + 1, avg_loss_across_batches))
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

        # print('Val Loss: (0:3f)'.format(avg_loss_across_batches))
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

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(True),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.layers(x)
        return x

class recording_dataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]