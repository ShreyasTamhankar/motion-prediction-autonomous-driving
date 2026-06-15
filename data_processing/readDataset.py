
from os.path import exists

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler

class dataGrabber:
    def __init__(self, csv_path,exclude_numbers):
        self.exclude_numbers = exclude_numbers
        self.file_path = csv_path






    def data_import(self):
        data_frames = []
        #exclude_numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,26, 27, 28, 29]

        # Iterate over the file numbers
        for i in range(0, 33):
            # Exclude specific file numbers
            if i not in self.exclude_numbers:
                # Construct the file path
                file_path_1 = f"{self.file_path}/{i:02d}_tracks.csv"

                file_path_2 = f"{self.file_path}/{i:02d}_tracksMeta.csv"

                # Read the CSV file and append to the list
                df_1 = pd.read_csv(file_path_1)
                df_2 = pd.read_csv(file_path_2)

                for i in range(len(df_1['trackId'])):
                    df_1.loc[i, 'trackId'] = df_2.loc[df_1.loc[i, 'trackId'], 'class']

                data_frames.append(df_1)

        # Concatenate DataFrames vertically
        concatenated_df = pd.concat(data_frames, axis=0)
        # Reset the index of the concatenated DataFrame
        concatenated_df.reset_index(drop=True, inplace=True)
        #data_df = concatenated_df.drop(['recordingId', 'trackLifetime','frame', 'width', 'length', 'lonVelocity', 'lonAcceleration', 'latVelocity','latAcceleration'], axis=1)
        #data_df = concatenated_df.to_numpy()
        data_df = concatenated_df
        return data_df
# Data only for physics based model
