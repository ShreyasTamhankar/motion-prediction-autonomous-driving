import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class graph_plot():

    def processing_for_plot(self,x_norm_ground, y_norm_ground, x_norm_pred, y_norm_pred):
        length = int(np.size(x_norm_ground, 0) * 0.7)
        x_norm_ground = x_norm_ground[length + 1::, :]
        x_norm_ground = x_norm_ground[::5]

        y_norm_ground = y_norm_ground[length + 1::, :]
        y_norm_ground = y_norm_ground[::5]

        x_norm_pred = x_norm_pred[length + 1::, :]
        x_norm_pred = x_norm_pred[::5]

        y_norm_pred = y_norm_pred[length + 1::, :]
        y_norm_pred = y_norm_pred[::5]

        return x_norm_ground, y_norm_ground, x_norm_pred, y_norm_pred


    def LSTM_PLOT(self, prediction_LSTM, Ground_LSTM, start, end,window_size):
        prediction_LSTM_X = prediction_LSTM[:, 0]
        prediction_LSTM_Y = prediction_LSTM[:, 1]

        Ground_Truth_X = Ground_LSTM[:, 0]
        Ground_Truth_Y = Ground_LSTM[:, 1]

        Ground_Truth_X = Ground_Truth_X[start:end]
        Ground_Truth_Y = Ground_Truth_Y[start:end]

        prediction_LSTM_X = prediction_LSTM_X[start:end]
        prediction_LSTM_Y = prediction_LSTM_Y[start:end]

        time_axis = np.arange(0, len(Ground_Truth_X), window_size)
        plt.plot(time_axis, Ground_Truth_X, label='X_Truth', color='blue')
        plt.plot(time_axis, prediction_LSTM_X, label='X_LSTM', color='red')

        plt.xlabel('Time')
        plt.ylabel('xCenter_LSTM')
        plt.title('xCenter_LSTM vs. Time')
        plt.legend()
        # Show the plot
        plt.show()

        time_axis = np.arange(0, len(Ground_Truth_Y), window_size)
        plt.plot(time_axis, Ground_Truth_Y, label='Y_Truth', color='blue')
        plt.plot(time_axis, prediction_LSTM_Y, label='Y_LSTM', color='red')

        plt.xlabel('Time')
        plt.ylabel('yCenter_LSTM')
        plt.title('yCenter_LSTM vs. Time')
        plt.legend()
        # Show the plot
        plt.show()

    def MLP_PLOT(self, prediction_MLP, Ground_MLP, start, end, window_size):
        prediction_MLP_X = prediction_MLP[:, 0]
        prediction_MLP_Y = prediction_MLP[:, 1]

        Ground_Truth_X = Ground_MLP[:, 0]
        Ground_Truth_Y = Ground_MLP[:, 1]

        Ground_Truth_X = Ground_Truth_X[start:end]
        Ground_Truth_Y = Ground_Truth_Y[start:end]

        prediction_MLP_X = prediction_MLP_X[start:end]
        prediction_MLP_Y = prediction_MLP_Y[start:end]

        time_axis = np.arange(0, len(Ground_Truth_X), window_size)
        plt.plot(time_axis, Ground_Truth_X, label='X_Truth', color='blue')
        plt.plot(time_axis, prediction_MLP_X, label='X_MLP', color='orange')

        plt.xlabel('Time')
        plt.ylabel('xCenter_MLP')
        plt.title('xCenter_MLP vs. Time')
        plt.legend()
        # Show the plot
        plt.show()

        time_axis = np.arange(0, len(Ground_Truth_Y), window_size)
        plt.plot(time_axis, Ground_Truth_Y, label='Y_Truth', color='blue')
        plt.plot(time_axis, prediction_MLP_Y, label='Y_MLP', color='orange')

        plt.xlabel('Time')
        plt.ylabel('yCenter_MLP')
        plt.title('yCenter_MLP vs. Time')
        plt.legend()
        # Show the plot
        plt.show()



    def CA_PLOT(self, x_norm_pred_CA,y_norm_pred_CA, X_center,Y_center, start, end,window_size):

        Ground_Truth_X = X_center[start:end]
        Ground_Truth_Y = Y_center[start:end]

        prediction_CA_X = x_norm_pred_CA[start:end]
        prediction_CA_Y = y_norm_pred_CA[start:end]

        time_axis = np.arange(0, len(Ground_Truth_X), window_size)
        plt.plot(time_axis, Ground_Truth_X, label='X_Truth', color='blue')
        plt.plot(time_axis, prediction_CA_X, label='X_CA', color='brown')

        plt.xlabel('Time')
        plt.ylabel('xCenter_CA')
        plt.title('xCenter_CA vs. Time')
        plt.legend()
        # Show the plot
        plt.show()

        time_axis = np.arange(0, len(Ground_Truth_Y), window_size)
        plt.plot(time_axis, Ground_Truth_Y, label='Y_Truth', color='blue')
        plt.plot(time_axis, prediction_CA_Y, label='Y_CA', color='brown')

        plt.xlabel('Time')
        plt.ylabel('yCenter_CA')
        plt.title('yCenter_CA vs. Time')
        plt.legend()
        # Show the plot
        plt.show()

    def BICYCLE_PLOT(self, prediction_Bicycle_X,prediction_Bicycle_Y,X_center,Y_center, start, end,window_size):

        Ground_Truth_X = X_center[start:end]
        Ground_Truth_Y = Y_center[start:end]

        prediction_Bicycle_X = prediction_Bicycle_X[start:end]
        prediction_Bicycle_Y = prediction_Bicycle_Y[start:end]

        time_axis = np.arange(0, len(Ground_Truth_X), window_size)
        plt.plot(time_axis, Ground_Truth_X, label='X_Truth', color='blue')
        plt.plot(time_axis, prediction_Bicycle_X, label='X_Bicycle', color='cyan')

        plt.xlabel('Time')
        plt.ylabel('xCenterBicycle_')
        plt.title('xCenter_Bicycle vs. Time')
        plt.legend()
        # Show the plot
        plt.show()

        time_axis = np.arange(0, len(Ground_Truth_Y), window_size)
        plt.plot(time_axis, Ground_Truth_Y, label='Y_Truth', color='blue')
        plt.plot(time_axis, prediction_Bicycle_Y, label='Y_Bicycle', color='cyan')

        plt.xlabel('Time')
        plt.ylabel('yBicycle_CA')
        plt.title('yCenter_Bicycle vs. Time')
        plt.legend()
        # Show the plot
        plt.show()

    def XGBR_PLOT(self, prediction_XGBR, Ground_XGBR, start, end,window_size):
        prediction_XGBR_X = prediction_XGBR[:, 0]
        prediction_XGBR_Y = prediction_XGBR[:, 1]

        Ground_Truth_X = Ground_XGBR[:, 0]
        Ground_Truth_Y = Ground_XGBR[:, 1]

        Ground_Truth_X = Ground_Truth_X[start:end]
        Ground_Truth_Y = Ground_Truth_Y[start:end]

        prediction_XGBR_X = prediction_XGBR_X[start:end]
        prediction_XGBR_Y = prediction_XGBR_Y[start:end]

        time_axis = np.arange(0, len(Ground_Truth_X), window_size)
        plt.plot(time_axis, Ground_Truth_X, label='X_Truth', color='blue')
        plt.plot(time_axis, prediction_XGBR_X, label='X_XGBR', color='purple')

        plt.xlabel('Time')
        plt.ylabel('xCenter_XGBR')
        plt.title('xCenter_XGBR vs. Time')
        plt.legend()
        # Show the plot
        plt.show()

        time_axis = np.arange(0, len(Ground_Truth_Y), window_size)
        plt.plot(time_axis, Ground_Truth_Y, label='Y_Truth', color='blue')
        plt.plot(time_axis, prediction_XGBR_Y, label='Y_XGBR', color='purple')


        plt.xlabel('Time')
        plt.ylabel('yCenter_XGBR')
        plt.title('yCenter_XGBR vs. Time')
        plt.legend()
        # Show the plot
        plt.show()

    def plot_all(self, prediction_LSTM, Ground_LSTM,prediction_MLP,x_norm_pred_CA,y_norm_pred_CA,prediction_Bicycle_X,prediction_Bicycle_Y,prediction_XGBR,start, end,window_size):
        prediction_LSTM_X = prediction_LSTM[:, 0]
        prediction_LSTM_Y = prediction_LSTM[:, 1]

        Ground_Truth_X = Ground_LSTM[:, 0]
        Ground_Truth_Y = Ground_LSTM[:, 1]

        Ground_Truth_X = Ground_Truth_X[start:end]
        Ground_Truth_Y = Ground_Truth_Y[start:end]

        prediction_LSTM_X = prediction_LSTM_X[start:end]
        prediction_LSTM_Y = prediction_LSTM_Y[start:end]

        prediction_MLP_X = prediction_MLP[:, 0]
        prediction_MLP_Y = prediction_MLP[:, 1]

        prediction_MLP_X = prediction_MLP_X[start:end]
        prediction_MLP_Y = prediction_MLP_Y[start:end]

        prediction_CA_X = x_norm_pred_CA[start:end]
        prediction_CA_Y = y_norm_pred_CA[start:end]

        prediction_Bicycle_X = prediction_Bicycle_X[start:end]
        prediction_Bicycle_Y = prediction_Bicycle_Y[start:end]

        prediction_XGBR_X = prediction_XGBR[:, 0]
        prediction_XGBR_Y = prediction_XGBR[:, 1]

        prediction_XGBR_X = prediction_XGBR_X[start:end]
        prediction_XGBR_Y = prediction_XGBR_Y[start:end]

        time_axis = np.arange(0, len(Ground_Truth_X), window_size)
        plt.plot(time_axis, Ground_Truth_X, label='X_Truth', color='blue')
        plt.plot(time_axis, prediction_LSTM_X, label='X_LSTM', color='red')
        plt.plot(time_axis, prediction_CA_X, label='X_CA', color='brown')
        plt.plot(time_axis, prediction_Bicycle_X, label='X_Bicycle', color='cyan')
        plt.plot(time_axis, prediction_MLP_X, label='X_MLP', color='orange')
        plt.plot(time_axis, prediction_XGBR_X, label='X_XGBR', color='purple')

        plt.xlabel('Time')
        plt.ylabel('xCenter')
        plt.title('xCenter vs. Time')
        plt.legend()
        # Show the plot
        plt.show()

        time_axis = np.arange(0, len(Ground_Truth_Y), window_size)
        plt.plot(time_axis, Ground_Truth_Y, label='Y_Truth', color='blue')
        plt.plot(time_axis, prediction_LSTM_Y, label='Y_LSTM', color='red')
        plt.plot(time_axis, prediction_CA_Y, label='Y_CA', color='brown')
        plt.plot(time_axis, prediction_Bicycle_Y, label='Y_Bicycle', color='cyan')
        plt.plot(time_axis, prediction_MLP_Y, label='Y_MLP', color='orange')
        plt.plot(time_axis, prediction_XGBR_Y, label='Y_XGBR', color='purple')

        plt.xlabel('Time')
        plt.ylabel('yCenter')
        plt.title('yCenter vs. Time')
        plt.legend()
        # Show the plot
        plt.show()