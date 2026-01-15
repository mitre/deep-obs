# deep-obs: Deep-Learned Observation Operators
`deep-obs` is a Python library implementing the methods described in "Deep-Learned Observation Operators for Artificial Intelligence Weather Forecasting Models." It provides a framework for replacing traditional, computationally expensive observation operators, like the Community Radiative Transfer Model (CRTM), with high-fidelity neural network approximations.


## 💡 Key Concepts
In numerical weather prediction (NWP) and data assimilation, the observation operator $H$ maps the model state $x$ to the observation space $y$:

$y=H(x) + \epsilon$

This library enables:

- **Learned Mappings**: Replace classic radiative transfer models with deep neural networks.
- **Direct Innovation Prediction**: improve the fidelity of the model by predicting innovations (observation minus background (OMB) of CRTM) directly.
- **Use observation operators in your AI weather model**: 

## 🚀 Installation
Below is an example of how to install an editable version of the `deep-obs` package.

**1. Clone this repository.**
```
git clone https://git.codev.mitre.org/scm/eida/obs-model.git
```

**2. In the directory of this repository, install an editable version of the deep-obs package.**
```
cd obs-model
python -m pip install -e .
```

## 🛠 Usage

### Downloading and preprocessing the data
1. **Download the data.** Use the script `download_from_ufs_replay.py` to download the needed data from the UFS replay repo (https://psl.noaa.gov/data/ufs_replay/) to your local system. This example command downloads relevant data from 2023.

~~~
python data/atms_predictor/download_from_ufs_replay.py ../data/ufs_replay_for_atms
~~~

2. **Preprocess the data.** Use the script `preprocess_data.py` to preprocess the data for more efficient training. This script extracts the needed input and output features for each observation and save all valid samples to .parquet files that can be easily loaded as tensors. This example command preprocesses the data from 2023 that we downloaded in the last step.

~~~
python data/atms_predictor/preprocess_data.py \
    --original_dir ../data/ufs_replay_for_atms \
    --preprocessed_dir ../data/ufs_atms_tensorized/2023
~~~


3. **Generate configs.** Use the script `generate_configs.py` to split the data into a train and test split and calculate the mean and standard deviation of each feature in the train split. This example command gets the configurations for clear-sky sea points from 2023.
~~~
python data/atms_predictor/generate_configs.py \
    --preprocessed_dir ../data/ufs_atms_tensorized/2023 \
    --config_dir d../ata/atms_predictor_configs/2023_valid_sea_clear \
    --constraints valid_obs sea_only clear_sky
~~~

### Training the models
Use the script `train.py` to train the model. This example command trains a model that predicts innovations (observation minus background (OMB)) on the data we prepared in the previous steps.
~~~
python train_atms_predictor.py \
    --preprocessed_dir ../data/ufs_atms_tensorized/2023 \
    --data_config_folder ../data/atms_predictor_configs/2023_valid_sea_clear \
    --config configs/atms_predictor/127_omb_more.yaml \
    --run_name sea_clear_127_omb_more_2023 \
    --n_workers 64
~~~

### Testing the model
Use the script `test.py` to test the model. This example command tests the model that we trained in the previous step.
~~~
python test_atms_predictor.py \
    --preprocessed_dir ../data/ufs_atms_tensorized/2023 \
    --data_config_folder ../data/atms_predictor_configs/2023_valid_sea_clear \
    --config configs/atms_predictor/127_omb_more.yaml \
    --run_name sea_clear_127_omb_more_2023 \
    --n_workers 64
~~~

## 📜 Citation
If you use this code or the methods in your research, please cite:

```
@article{lieberman2026deep,
  title={Deep-Learned Observation Operators for Artificial Intelligence Weather Forecasting Models},
  author={Kelsey Lieberman, Laura Slivinski, Matt Bender, Chris Miller, Josh DaRosa, Nick Krall, Mohammad Ridhwaan Alam, Nick Silverman, Sergey Frolov},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2026}
}
```

Copyright ©2026 The MITRE Corporation. ALL RIGHTS RESERVED. Under review. Public Release Case Number XX-XXXX.