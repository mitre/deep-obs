# (C) 2026 The MITRE Corporation. All Rights Reserved.

import pandas as pd
import os
import os.path as osp
import argparse
import random
import json
from sklearn.model_selection import train_test_split


def get_mean_and_stdevs(preprocessed_dir, samples_df):
    '''
    Function that computes the mean and standard deviation of 
    all features over a set of observations specified in samples_df.

    Args:
        - preprocessed_dir (str): path to preprocessed data directory
        - samples_df (pd.Dataframe): dataframe of timefolder and indices of all samples

    Returns:
        - results_df (pd.Dataframe): dataframe containing the means and standard
            deviations for all features in the .parquet files.
    '''
    cummulative_sum = None
    cummulative_sum_of_squares = None
    total_count = 0

    for timefolder_file in samples_df['timefolder_file'].unique():
        # Find the indices corresponding to that timefolder_file in samples_df
        timefolder_indices = samples_df[samples_df['timefolder_file'] == timefolder_file]['idx']

        # Read the timefolder_file and extract the indices in samples_df
        timefolder_df = pd.read_parquet(osp.join(preprocessed_dir, timefolder_file))
        df = timefolder_df.loc[timefolder_indices]

        # Calculate cummulative values needed for means and stdevs
        if cummulative_sum is None and cummulative_sum_of_squares is None:
            cummulative_sum = df.sum()
            cummulative_sum_of_squares = (df ** 2).sum()
        else:
            cummulative_sum += df.sum()
            cummulative_sum_of_squares += (df ** 2).sum()
        
        total_count += len(df)

    means = cummulative_sum / total_count
    variances = (cummulative_sum_of_squares / total_count) - (means ** 2)
    stdevs = variances ** 0.5

    return pd.DataFrame({
        'mean': means,
        'stdev': stdevs
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Script that finds all observations in' \
    'a directory and 1) partitions observations into train and test sets, 2) computes ' \
    'means and standard deviations for all features in the train set, 3) saves relevant' \
    'info to a config directory.')
    parser.add_argument('--preprocessed_dir', '-pd', help="Path to local directory where " \
                        "where preprocessed data is saved.", required=True)
    parser.add_argument('--data_config_dir', '-cd', help="Path to directory where all data " \
                        " configurations will be saved.")
    parser.add_argument('--train_percent', type=float, default=80., 
                        help="Percentage of observations to put into the train set.")
    parser.add_argument('--seed', type=int, default=1,
                        help="Random seed.")
    parser.add_argument('--constraints', nargs='+', default=['valid_obs', 'ocean_only', 'clear_sky'],
                        help='Constraints of observations to include.')
    parser.add_argument('--dont_normalize', default=["spfh", "clwmr", "grle", "icmr", "rwmr", "snmr", "nicp", "ntrnc",
                        "clwmr-integrated", "grle-integrated", "icmr-integrated", "rwmr-integrated", "snmr-integrated"], 
                        # Do normalize nicp-integrated and ntrnc-integrated
                        help="Variables to avoid normalizing. Fill these rows with mean=0, stdev=1.")
    args = parser.parse_args()
    
    N_OBS_CHANNELS = 22 # Number of observation channels in ATMS sensor
    N_MODEL_LEVELS = 127 # Number of model levels in UFS replay data
    INVALID_VALUE = 9.9999998e+10 # Value corresponding to nan in ATMS data
    CLEAR_SKY_THRESHOLD = 0.05 # Threshold to determine whether a pixel is clear sky
    IMPLEMENTED_CONSTRAINTS = ['valid_obs', 'ocean_only', 'clear_sky', 'valid_bilinear']

    for constraint in args.constraints:
        assert constraint in IMPLEMENTED_CONSTRAINTS, f'{constraint=} is not in {IMPLEMENTED_CONSTRAINTS=}.'

    random.seed(args.seed)

    if not osp.exists(args.data_config_dir):
        os.makedirs(args.data_config_dir)

    # Get all samples that meet constraints
    samples = pd.DataFrame(columns=['timefolder_file', 'idx'])
    n_constrained = {k: 0 for k in args.constraints}
    for timefolder_file in os.listdir(args.preprocessed_dir):
        df = pd.read_parquet(osp.join(args.preprocessed_dir, timefolder_file))
        
        # Find which observations meet each constraint
        constraint_bools = {}
        
        # Filter out samples that have an invalid value for at least one BT channel
        if 'valid_obs' in args.constraints:
            constraint_bools['valid_obs'] = -df[[f'Observation-{i}' for i in range(N_OBS_CHANNELS)]].eq(INVALID_VALUE).any(axis=1)

        # Filter out samples that are not on the 'ocean' according to the land-bilinear variable
        if 'ocean_only' in args.constraints:
            constraint_bools['ocean_only'] = df[f'land-bilinear'].eq(0)
        
        # Filter out samples that have NaN values for bilinear variables
        # Not necessary if using the ocean_only constraint or not using any bilinear variables
        if 'valid_bilinear' in args.constraints:
            constraint_bools['valid_bilinear'] = -df[f'land-bilinear'].isna()

        # Filter out samples that have clouds above a certain threshold
        if 'clear_sky' in args.constraints:
            constraint_bools['clear_sky'] = -df[f'clw_obs'].gt(CLEAR_SKY_THRESHOLD)
        

        # Track the number of samples that don't meet each constraint
        for constraint in args.constraints:
            n_constrained[constraint] += len(df) - sum(constraint_bools[constraint])

        # Find which observations meet all constraints
        all_constraints_bool = pd.concat(constraint_bools.values(), axis=1).all(axis=1)
        
        # Add timefolder, idx of each valid obs to the samples
        timefolder_samples = pd.DataFrame({'timefolder_file': timefolder_file, 'idx': df.index[all_constraints_bool]})
        samples = pd.concat([samples, timefolder_samples])
        print(f'{timefolder_file} has {len(timefolder_samples)} samples.')

    # Save n_constrained to file
    with open(f'{args.data_config_dir}/n_constrained.json', 'w') as file:
        json.dump(n_constrained, file)
    
    print(f'{len(samples):,} samples met all constraints.')
    for k, v in n_constrained.items():
        print(f'{v:,} samples did not meet the {k} constraint.')
    
    # Separate samples into train and test split. Save dataframes with info for each of these
    split_dfs = {}
    split_dfs['train'], split_dfs['test'] = train_test_split(samples, train_size=args.train_percent/100, random_state=args.seed)
    for split_name in split_dfs.keys():
        split_dfs[split_name] = split_dfs[split_name].sort_values(by=['timefolder_file', 'idx']).reset_index(drop=True)
        split_dfs[split_name].to_csv(f'{args.data_config_dir}/config_{args.seed}_{args.train_percent}' \
                        f'_{split_name}.csv')
        print(f'{split_name} split has {len(split_dfs[split_name]):,} samples.')

    # Calculate mean and stdev of each feature in train_split dataset
    means_and_stdevs = get_mean_and_stdevs(args.preprocessed_dir, split_dfs['train'])

    # Fill variables to avoid normalizing with mean=0, stdev=1
    for feature in means_and_stdevs.index:
        if feature in args.dont_normalize:
            means_and_stdevs.loc[feature] = [0, 1]
        elif '-' in feature:
            parts = feature.split('-')
            if parts[0] in args.dont_normalize and parts[1].isdigit():
                means_and_stdevs.loc[feature] = [0, 1]

    # Save final means_and_stdevs to file
    means_and_stdevs.to_csv(f'{args.data_config_dir}/config_{args.seed}_{args.train_percent}_' \
                            'means_and_stdevs.csv')
    print(means_and_stdevs)
    