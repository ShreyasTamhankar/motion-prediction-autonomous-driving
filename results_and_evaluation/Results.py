import numpy as np
import os
class results():
    def __init__(self, current_directory):
        self.current_directory = current_directory

    def prediction_data_LSTM(self,predicted_LSTM):
        current_directory = os.getcwd()

        # Define the filename for your CSV file (e.g., "my_data.csv")
        csv_filename = "predicted_LSTM.csv"
        # Create the full path to the CSV file in the current directory
        csv_path = os.path.join(self.current_directory, csv_filename)
        column_names = "X_pred,Y_pred"
        # Save the 2D NumPy array to the CSV file
        np.savetxt(csv_path, predicted_LSTM, delimiter=",", header=column_names, comments="")

    def prediction_data_MLP(self,predicted_MLP):
        current_directory = os.getcwd()

        # Define the filename for your CSV file (e.g., "my_data.csv")
        csv_filename = "predicted_MLP.csv"
        column_names = "X_pred,Y_pred"
        # Create the full path to the CSV file in the current directory
        csv_path = os.path.join(self.current_directory, csv_filename)

        # Save the 2D NumPy array to the CSV file
        np.savetxt(csv_path, predicted_MLP, delimiter=",", header=column_names, comments="")

    def prediction_data_XGB(self,predicted_XGBR):
        current_directory = os.getcwd()

        # Define the filename for your CSV file (e.g., "my_data.csv")
        csv_filename = "predicted_XGB.csv"
        column_names = "X_pred,Y_pred"
        # Create the full path to the CSV file in the current directory
        csv_path = os.path.join(self.current_directory, csv_filename)

        # Save the 2D NumPy array to the CSV file
        np.savetxt(csv_path, predicted_XGBR, delimiter=",", header=column_names, comments="")

    def prediction_data_CA(self,predictions_CA,):
        current_directory = os.getcwd()

        # Define the filename for your CSV file (e.g., "my_data.csv")
        csv_filename = "predictions_CA.csv"
        column_names = "X_pred,Y_pred"
        # Create the full path to the CSV file in the current directory
        csv_path = os.path.join(self.current_directory, csv_filename)

        # Save the 2D NumPy array to the CSV file
        np.savetxt(csv_path, predictions_CA, delimiter=",", header=column_names, comments="")

    def prediction_data_Bicycle(self,predicted_Bicycle):
        current_directory = os.getcwd()

        # Define the filename for your CSV file (e.g., "my_data.csv")
        csv_filename = "predicted_Bicycle.csv"
        column_names = "X_pred,Y_pred"
        # Create the full path to the CSV file in the current directory
        csv_path = os.path.join(self.current_directory, csv_filename)

        # Save the 2D NumPy array to the CSV file
        np.savetxt(csv_path, predicted_Bicycle, delimiter=",", header=column_names, comments="")
