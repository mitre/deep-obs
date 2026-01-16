# deep-obs: Deep-Learned Observation Operators
`deep-obs` is a Python library implementing the methods described in "Deep-Learned Observation Operators for Artificial Intelligence Weather Forecasting Models." It provides a framework for replacing traditional, computationally expensive observation operators, like the Community Radiative Transfer Model (CRTM), with high-fidelity neural network approximations.


## 💡 Key Concepts
In numerical weather prediction (NWP) and data assimilation, the observation operator $H$ maps the model state $x$ to the observation space $y$:

$y=H(x) + \epsilon$

This library enables:

- **Learned Mappings**: Replace classic radiative transfer models with fast deep neural networks.
- **Direct Innovation Prediction**: Improve the fidelity of the model by predicting innovations (observation minus background (OMB) of CRTM) directly.
- **AI Forecast Models with Observation Operators**: Use code from this repository to add an observation operator to your AI weather forecasting or data assimilation models.

## 🚀 Installation
Below is an example of how to install an editable version of the `deep_obs` package.

**1. Clone this repository.**
```
git clone https://git.codev.mitre.org/scm/eida/deep-obs.git
```

**2. In the directory of this repository, install an editable version of the `deep_obs` package.**
```
cd deep-obs
python -m pip install -e .
```

## 🛠 Usage

### Downloading and preprocessing the data
1. **Download the data.** `download_from_ufs_replay.py` downloads specified data from the UFS replay repo (https://psl.noaa.gov/data/ufs_replay/) to your local system. This example command downloads the data from 2022 used in the paper.

~~~
python src/deep_obs/download_from_ufs_replay.py data/ufs_replay
~~~

2. **Preprocess the data.** `preprocess_data.py` extracts the needed input and output features for each observation and saves them in parquet format for efficient training/testing. This example command preprocesses the data from the previous step.

~~~
python src/deep_obs/preprocess_data.py \
    --original_dir data/ufs_replay \     
    --preprocessed_dir data/2022_preprocessed
~~~

3. **Generate configs.** `generate_configs.py` splits the data into a train and test split and calculates the mean and standard deviation of each feature in the train split. This example command gets the configurations for clear-sky ocean points from 2022.
~~~
python src/deep_obs/generate_configs.py \
    --preprocessed_dir data/2022_preprocessed \
    --data_config_dir data_configs/2022_valid_sea_clear \
    --constraints valid_obs sea_only clear_sky
~~~

### Training the models
`train.py` trains models using specified configurations. This example command trains a model that predicts innovations (observation minus background (OMB)) on the data we prepared in the previous steps.
~~~
python src/deep_obs/train.py \
    --preprocessed_dir ../data/ufs_atms_tensorized/2023 \
    --data_config_folder ../data/atms_predictor_configs/2023_valid_sea_clear \
    --config configs/atms_predictor/127_omb_more.yaml \
    --run_name sea_clear_127_omb_more_2023 \
    --n_workers 64
~~~

### Testing the model
`test.py` tests pre-trained models on specified datasets. This example command tests the model that we trained in the previous step.
~~~
python src/deep_obs/test.py \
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