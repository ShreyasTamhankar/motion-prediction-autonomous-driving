import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler


class preprocessing_Data:
    def label_Encoding(self, data_df):
        le = LabelEncoder()
        vehicle_class = data_df['trackId'].unique()
        # Extract Precipitation Type as an array
        vehicle_class = data_df['trackId']
        # vehicle_class
        # label encode the 'Precip Type' column
        data_df['trackId'] = le.fit_transform(vehicle_class)

        # get the actual categorical values and their corresponding encoded values
        encoded_values = list(le.classes_)
        # encoded_values
        actual_values = list(data_df['trackId'].unique())
        # actual_values
        # print the actual values and their encoded values
        for i in range(len(encoded_values)):
            print(f'{actual_values[i]}: {encoded_values[i]}')
        return data_df

    def norm_data(self, data_df):
        scaler = MinMaxScaler(feature_range=(0, 1))
        Normed_data = scaler.fit_transform(data_df)
        return Normed_data

    def down_sampling(self, Vals, D):
        tracks_comb_downsampled = Vals[::D]
        return tracks_comb_downsampled

