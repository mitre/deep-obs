## Training and testing the ATMs predictor (H Operator)
This readme contains instructions for training and 

### Preparing the data
1. **Download the data.** Use the script in `data/atms_predictor/download_from_ufs_replay.py` to download the needed data from the UFS replay repo (https://psl.noaa.gov/data/ufs_replay/) to your local system. This example command downloads relevant data from 2023.

~~~
python data/atms_predictor/download_from_ufs_replay.py ../data/ufs_replay_for_atms
~~~

2. **Preprocess the data.** Use the script in `data/atms_predictor/preprocess_data.py` to preprocess the data for more efficient training. This script extracts the needed input and output features for each observation and save all valid samples to .parquet files that can be easily loaded as tensors. This example command preprocesses the data from 2023 that we downloaded in the last step.

~~~
python data/atms_predictor/preprocess_data.py \
    --original_dir ../data/ufs_replay_for_atms \
    --preprocessed_dir ../data/ufs_atms_tensorized/2023
~~~


3. **Generate configs.** Use the script in `add-da/data/atms_predictor/generate_configs.py` to split the data into a train and test split and calculate the mean and standard deviation of each feature in the train split. This example command gets the configurations for clear-sky sea points from 2023.
~~~
python data/atms_predictor/generate_configs.py \
    --preprocessed_dir ../data/ufs_atms_tensorized/2023 \
    --config_dir d../ata/atms_predictor_configs/2023_valid_sea_clear \
    --constraints valid_obs sea_only clear_sky
~~~

### Training the model
Use the script in `train_atms_predictor.py` to train the model. This example command trains a model that predicts observation minus background (OMB) on the data we prepared in the previous steps.
~~~
python train_atms_predictor.py \
    --preprocessed_dir ../data/ufs_atms_tensorized/2023 \
    --data_config_folder ../data/atms_predictor_configs/2023_valid_sea_clear \
    --config configs/atms_predictor/127_omb_more.yaml \
    --run_name sea_clear_127_omb_more_2023 \
    --n_workers 64
~~~

### Testing the model
Use the script in `test_atms_predictory.py` to test the model. This example command tests the model that we trained in the previous step.
~~~
python test_atms_predictor.py \
    --preprocessed_dir ../data/ufs_atms_tensorized/2023 \
    --data_config_folder ../data/atms_predictor_configs/2023_valid_sea_clear \
    --config configs/atms_predictor/127_omb_more.yaml \
    --run_name sea_clear_127_omb_more_2023 \
    --n_workers 64
~~~