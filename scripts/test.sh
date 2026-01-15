#!/bin/bash
#SBATCH --partition=minor-use-case
#SBATCH --nodes=1               # Number of nodes
#SBATCH --ntasks=1              # Number of tasks
#SBATCH --cpus-per-task=64       # Number of CPU cores per task
#SBATCH --mem=64G               # Memory per node 
#SBATCH --gres=gpu:1

nvidia-smi
source /projects/dbc/conda_install/etc/profile.d/conda.sh
conda activate anemoi_w_nccl_v3

# Add add_da package to python path
export PYTHONPATH="add_da:$PYTHONPATH"

config=$1
year=$2
surface=$3

# Test 
aux_features="lat lon filename Obs_Time land clw_obs "
for i in {0..21}; do
  aux_features+="Observation-$i "
  aux_features+="CRTM-$i "
  aux_features+="Obs_Minus_Forecast_adjusted-$i "
done
echo $aux_features
python3 -u scripts/obs_model/test.py \
    --config scripts/obs_model/configs/${config}.yaml \
    --run_name obs_paper/${config}_${surface}_${year} \
    --data_config_folder /projects/dbc/kelsey/data/atms_predictor_configs/${year}_valid_${surface} \
    --aux_features $aux_features \
    --preprocessed_dir /projects/dbc/kelsey/data/ufs_atms_tensorized/2022