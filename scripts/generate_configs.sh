#!/bin/bash

source ~/env_dbc/bin/activate
year=$1
processed_dir='ufs_atms_tensorized_analysis'
config_dir='atms_predictor_analysis_configs'

# Get configs for valid_obs/sea_only/clear_sky constraints
python3 -u data/obs_model/generate_configs.py \
        -pd /projects/dbc/kelsey/data/${processed_dir}/${year} \
        -cd /projects/dbc/kelsey/data/${config_dir}/${year}_valid_sea_clear \
        --constraints valid_obs sea_only clear_sky

# Get configs for valid_obs/sea_only constraints
python3 -u data/obs_model/generate_configs.py \
        -pd /projects/dbc/kelsey/data/${processed_dir}/${year} \
        -cd /projects/dbc/kelsey/data/${config_dir}/${year}_valid_sea \
        --constraints valid_obs sea_only

# Get configs for valid_obs constraint
python3 -u data/obs_model/generate_configs.py \
        -pd /projects/dbc/kelsey/data/${processed_dir}/${year} \
        -cd /projects/dbc/kelsey/data/${config_dir}/${year}_valid_all \
        --constraints valid_obs

# Get configs for valid_obs/clear_sky constraints
python3 -u data/obs_model/generate_configs.py \
        -pd /projects/dbc/kelsey/data/${processed_dir}/${year} \
        -cd /projects/dbc/kelsey/data/${config_dir}/${year}_valid_clear \
        --constraints valid_obs clear_sky