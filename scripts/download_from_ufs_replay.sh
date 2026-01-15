#!/bin/bash

year=$1
start_month=$2
start_day=$3
end_month=$4
end_day=$5

source ~/env_dbc/bin/activate
echo "Start month: $start_month, start day: $start_day, end month: $end_month, end day: $end_day"
python3 -u data/obs_model/download_from_ufs_replay.py \
        /projects/dbc/kelsey/data/ufs_replay_for_atms/ \
        --start_date $year 1 1 \
        --min_date $year $start_month $start_day \
        --max_date $year $end_month $end_day