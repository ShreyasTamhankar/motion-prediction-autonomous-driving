import numpy as np
import pandas as pd
import sys
sys.path.append('data_processing/')
from Preprocessing_data import preprocessing_Data
obj_data = preprocessing_Data()

class data_Prepare:

    def physics_Data(self, data_df):
        #numeric_columns = df.select_dtypes(include=['float64', 'float32', 'int64', 'int32'])
        #numpy_array = numeric_columns.to_numpy()
        data_df = obj_data.label_Encoding(data_df)
        return data_df

    def nn_Data(self, data_df,pastHistory,predictionHorizon):
        processed_data = obj_data.label_Encoding(data_df)
        processed_data = obj_data.norm_data(processed_data)
        processed_data = obj_data.down_sampling(processed_data, 5)
        processed_data = pd.DataFrame(processed_data)
        #X_data = data_df[['xCenter', 'xVelocity', 'xAcceleration', 'yCenter', 'yVelocity', 'yAcceleration', 'trackId']]
        #X_center = data_df[['xCenter', 'yCenter']]
        input_Data = processed_data.iloc[:, [1] + list(range(4, 7)) + list(range(9, 13))]
        ground_Truth = processed_data.iloc[:, list(range(4, 6))]
        input_Data = np.array(input_Data)
        ground_Truth = np.array(ground_Truth)
        input_Data = np.array([input_Data[i-pastHistory:i].copy().flatten() for i in range(pastHistory,len(input_Data))])
        ground_Truth = np.array([ground_Truth[i:i+predictionHorizon].copy().flatten() for i in range(1,len(ground_Truth)-predictionHorizon+1)])
        #input_Data = pd.DataFrame(input_Data)

        return input_Data, ground_Truth

    def LSTM_Data(self,data_df,pastHistory):
        processed_data = obj_data.label_Encoding(data_df)
        processed_data = obj_data.norm_data(processed_data)
        preparedData = obj_data.down_sampling(processed_data, 5)
        preparedData = pd.DataFrame(preparedData)
        X_data = preparedData.iloc[:, [1] + list(range(4, 7)) + list(range(9, 13))]
        X_data = np.array(X_data)
        X_center = preparedData.iloc[:, list(range(4, 6))]
        X_center = np.array(X_center)
        X_input = np.array([X_data[i - pastHistory:i].copy() for i in range(pastHistory, len(X_data))])
        Y_output = X_center[pastHistory:,:]
        return X_input,Y_output

    def XGB_Data(self,data_df,pastHistory,predictionHorizon):
        processed_data = obj_data.label_Encoding(data_df)
        processed_data = obj_data.norm_data(processed_data)
        preparedData = obj_data.down_sampling(processed_data, 5)
        preparedData = pd.DataFrame(preparedData)
        X_data = preparedData.iloc[:, [1] + list(range(4, 7)) + list(range(9, 13))]
        X_data = np.array(X_data)
        X_center = preparedData.iloc[:, list(range(4, 6))]
        X_center = np.array(X_center)
        X_input = np.array([X_data[i-pastHistory:i].flatten().copy() for i in range(pastHistory,len(X_data))])
        Y_output = X_center[1:len(X_center)-predictionHorizon+1,:]
        return X_input,Y_output

