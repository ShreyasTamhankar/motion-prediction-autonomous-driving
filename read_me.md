# SEMINAR ELECTROMOBILITY SS 2023

# Motion Prediction - Group 21

A comparative analysis of vehicle model prediction algorithms for predefined time windows in autonomous driving.
## Folder Structure - 

The entire folder structure is as follows:

### `Group_21_Motion_Prediction`
- **`code`**
  -**`data_preprocessing`**
    - **`dataset`**
      - **`data`**
    - **`readDataset.py`**
    - **`preProcessing.py`**
    - **`dataPreparation.py`**
  - **`training_and_testing`**
    - **`Constant_Acceleration.py`**
    - **`Bicycle_Model.py`**
    - **`MLP.py`**
    - **`LSTM.py`**
    - **`XGBoosting`**
  - **`results_and_evaluation`**
    - **`plot.py`**
    - **`PredictionValues`**
      - **`predicted_CA.csv`**
      - **`predicted_Bicycle.csv`**
      - **`predicted_MLP.csv`**
      - **`predicted_LSTM.csv`**
      - **`predicted_XGB.csv`**
  - **`main.ipynb`**
  - **`venv`**
  - **`requirement.txt`**
- **`project_report`**
  - **`Report_Tamhankar_Joshi_Pachhapur`**
- **`read_me.md`**

### Programme Execution Flow

1. Extract the `Group_21_Motion_Prediction` file to a location.
2. Make sure that the required libraries are installed in the `venv` virtual environment. 
   This can be done by running the following command in the terminal:
	> pip install -r requirements.txt
3. Open the project and run `readDataset.py`,`preProcessing.py`,`dataPreparation.py`,`Constant_Acceleration.py`,...
   ...`Bicycle_Model.py`,`MLP.py`,`LSTM.py`,`XGBoosting`, and `plot.py` files.
4. Then run the `main.ipynb` file to execute the project.
