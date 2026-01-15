#!/bin/bash
#SBATCH --partition=minor-use-case
#SBATCH --nodes=1               # Number of nodes
#SBATCH --ntasks=1              # Number of tasks
#SBATCH --cpus-per-task=64       # Number of CPU cores per task
#SBATCH --mem=64G               # Memory per node 
#SBATCH --gres=gpu:1


config=$1
year=$2
surface=$3

nvidia-smi
source ~/env_dbc/bin/activate

aux_features="lat lon filename Obs_Time land-bilinear clw_obs "
for i in {0..21}; do
  aux_features+="Observation-$i "
  aux_features+="CRTM-$i "
  aux_features+="Obs_Minus_Forecast_adjusted-$i "
done
echo $aux_features
python3 -u test.py \
    -c configs/atms_predictor/${config}.yaml \
    -n ${config}_${surface}_${year} \
    --n_workers 64 \
    --data_config_folder /projects/dbc/kelsey/data/atms_predictor_configs/${year}_regridded_valid_${surface} \
    --aux_features $aux_features \
    --preprocessed_dir /projects/dbc/kelsey/data/ufs_regridded_atms_tensorized/2023 \
    --test_data_file_abs \
    --test_data_file /projects/dbc/kelsey/data/atms_predictor_configs/2023_regridded_valid_${surface}/config_jan_4.csv \
    --results_dir results_jan_4_2023

    # --preprocessed_dir /projects/dbc/kelsey/data/ufs_atms_tensorized/2022

    # For Jan. 4, 2023 experiments