# (C) 2026 The MITRE Corporation. All Rights Reserved.

import os.path as osp
import numpy as np
import xarray as xr
import pandas as pd
import argparse
from datetime import datetime
import os
import traceback

from deep_obs.download_from_ufs_replay import generate_dates, get_next_datetime


def open_xr(file_name, squeeze=None, verbose=False):
    '''
    Function that loads an xarray dataset into memory.
    Args:
        - file_name (string): name of file to open
        - squeeze (string): (optional) variable to squeeze on 
                            (must be 1 dimension). 
        - verbose (boolean): whether to print progress statements.

    Returns:
        - data (xarray dataset): data from file_name
    '''
    if verbose:
        print(f'Loading {file_name}...', end='')
    data = xr.open_dataset(file_name)
    if squeeze is not None:
        data = data.squeeze(squeeze)
    if verbose:
        print(f'Done.')
    return data
    

def convert_to_array(dataset, nickname=None, verbose=False):
    '''
    Function that converts xarray dataset to a numpy array.
    Args:
        - dataset (xarray dataset): dataset to convert
        - nickname (string): (optional) name to display
                            in print statement. 
        - verbose (boolean): whether to print progress statements.

    Returns:
        - array (numpy ndarray): array version of dataset
    '''
    if verbose:
        if nickname is None:
            nickname = '?'
        print(f'Converting {nickname} to array...', end='')
    array = dataset.to_array().values
    if verbose:
        print('Done.')
    return array


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Script that extracts data needed"
                        "for training an observation operator. Saves all bfg, sfg, and ATMS" \
                        "data from a given timefolder in a pandas dataframe in .parquet format.")
    parser.add_argument('--original_dir', '-od', help="Path to local directory where original " \
                        "data is saved.", required=True)
    parser.add_argument('--preprocessed_dir', '-pd', help="Path to local directory where " \
                        "where preprocessed data will be saved.", required=True)
    parser.add_argument('--start_date', type=int, nargs=3, default=[2022, 1, 1], 
                        help="Date to start preprocessing data.")
    parser.add_argument('--end_date', type=int, nargs=3, default=[2022, 12, 31],
                        help="Date to stop preprocessing data.")
    parser.add_argument('--hours', type=int, nargs='+', default=[0, 6, 12, 18],
                        help="Hours to preprocess data. By default, we use all 4" \
                            "available hours per day.")
    parser.add_argument('--interval_days', type=int, default=3, 
                        help="Determines the number of days to skip between " \
                        "valid days. (eg, 3 means data will be preprocessed every 3 days)." \
                        "Note: we download from all --hours on valid days.")
    parser.add_argument('--min_date', type=int, nargs=3, default=None, 
                        help="Optional argument to allow parallelization. " \
                        "Script will skip preprocessing data from data before this day.")
    parser.add_argument('--max_date', type=int, nargs=3, default=None,
                        help="Optional argument to allow parallelization. " \
                        "Script will skip preprocessing data after this day.")
    parser.add_argument('--verbose', action=argparse.BooleanOptionalAction, default=True,
                        help="Whether to print status updates.")
    parser.add_argument('--analysis_model_state', default=False,
                        action=argparse.BooleanOptionalAction,
                        help="Whether to use forecast or analysis model states. \
                        If False, then forecast model states will be used \
                        (bfg and sfg files at fhr06 in the same timefolder as the observations). \
                        If True, then analysis model states will be used \
                        (bfg and sfg files at fhr00 in the next timefolder as the observations).")
    parser.add_argument('--atms_satellite', default='npp', 
                        help="Satellite to use for ATMS sensor. Options are npp, n19, n20.")
    parser.add_argument('--sfg_vars', nargs='*', 
                        default=[
                            'tmp', 'spfh', # temp and specific humidity
                            'clwmr', 'grle', 'icmr', 'rwmr', 'snmr', # hydrometeor mixing ratios
                            'nicp', 'ntrnc' # cloud ice water and rain number concentrations
                        ], 
                        help="Variables to track from sfg (atmospheric) file." \
                            "These variables will have 1 value for each model " \
                            "level (ie, 127 values) for each observation.")
    parser.add_argument('--sfg_vars_integrate', nargs='*',
                        default=  [
                            'clwmr', 'grle', 'icmr', 'rwmr', 'snmr', # hydrometeor mixing ratios
                            'nicp', 'ntrnc' # cloud ice water and rain number concentrations
                        ],
                        help="Variables to integrate over pressure level (compress 3D field to 2D field)"
                        )
    parser.add_argument('--bfg_vars', nargs='+', 
                        default=[
                            'pressfc', 'tmpsfc', 'ugrd10m', 'vgrd10m', # original surface variables
                            'land', 'lfrac', 'veg', 'sotyp', 'soill1', 'icec', 'sfcr', 'snod', 'snowc_ave' # emissivity precursors
                            ], 
                        help="Variables to track from bfg (surface) files." \
                            "These variables will have one value for each observation.")
    parser.add_argument('--sfg_bilinear_vars', nargs='+',
                        default=None,
                        help="Variables to track from sfg (atmospheric) files using bilinear" \
                        "interpolation. These variables will have one value for each " \
                        "observation.")
    parser.add_argument('--bfg_bilinear_vars', nargs='+',
                        default=['land'],
                        help="Variables to track from bfg (surface) files using bilinear" \
                        "interpolation. These variables will have one value for each " \
                        "observation.")
    parser.add_argument('--atms_vars_per_obs', nargs='+', 
                        default=['Sat_Zenith_Angle', 'Scan_Angle', 'Sat_Azimuth_Angle', 
                                 'Obs_Time', 'clw_guess_retrieval', 'clw_obs'], 
                        help="Variables to track from ATMS files."
                        "Only the values from the first channel are tracked (ie, there" \
                        "is one value per observation.")
    parser.add_argument('--atms_vars_per_channel', nargs='+', 
                        default=['Observation', 'Obs_Minus_Forecast_adjusted', 'Emissivity'],
                        help="Variables to track from the ATMS files. All values are tracked" \
                        "(ie, there is N_OBS_CHANNELS values per observation.)")
    parser.add_argument('--get_crtm_preds', action=argparse.BooleanOptionalAction,
                    default=True,
                    help="Whether to add CRTM predictions to preprocessed dataframes"
                    "Note: CRTM predictions = 'Observation' - 'Obs_Minus_Forecast_adjusted'," \
                    "so both of these values must be included in atms_vars_per_channel.")
    args = parser.parse_args()

    N_OBS_CHANNELS = 22 # Number of observation channels in ATMS sensor
    N_MODEL_LEVELS = 127 # Number of model levels in UFS replay data
    # Pressures associated with each of the 127 model levels
    PRESSURES = [0.01, 0.02, 0.03, 0.05, 0.07, 0.11, 0.16, 0.23, 0.32, 0.45, 0.62, 0.84, 1.12, 1.48, 1.93, 2.48, 3.15, 3.95, 4.9, 6.02, 7.32, 8.8, 10.49, 12.39, 14.5, 16.84, 19.4, 22.18, 25.19, 28.42, 31.87, 35.54, 39.42, 43.51, 47.81, 52.33, 57.07, 62.05, 67.28, 72.79, 78.58, 84.68, 91.09, 97.82, 104.9, 112.32, 120.09, 128.24, 136.76, 145.66, 154.96, 164.66, 174.75, 185.26, 196.18, 207.51, 219.25, 231.39, 243.95, 256.9, 270.25, 283.98, 298.08, 312.53, 327.32, 342.43, 357.84, 373.53, 389.47, 405.63, 421.99, 438.52, 455.18, 471.94, 488.78, 505.65, 522.53, 539.37, 556.15, 572.83, 589.38, 605.77, 621.97, 637.94, 653.67, 669.13, 684.29, 699.14, 713.65, 727.8, 741.59, 755.0, 768.02, 780.64, 792.85, 804.66, 816.06, 827.04, 837.62, 847.78, 857.54, 866.9, 875.87, 884.46, 892.66, 900.49, 907.98, 915.1, 921.88, 928.35, 934.49, 940.35, 945.88, 951.15, 956.14, 960.89, 965.36, 969.61, 973.64, 977.43, 981.02, 984.42, 987.61, 990.65, 993.51, 996.23, 998.78]

    if not osp.exists(args.preprocessed_dir):
        os.makedirs(args.preprocessed_dir)

    # For each timefolder, read data and save to pandas dataframe
    dates = generate_dates(datetime(*args.start_date), datetime(*args.end_date),
                        interval_days=args.interval_days, min_date=args.min_date, max_date=args.max_date)
    datehours = [(date, hour) for date in dates for hour in args.hours]
    if args.verbose:
        print(f"Preprocessing data for the following dates at these times: {args.hours}.")
        for date in dates:
            print(date.date())

    if args.sfg_vars_integrate is not None:
        for sfg_var in args.sfg_vars:
            assert sfg_var in args.sfg_vars, f"{sfg_var} is in args.sfg_vars_integrate, but not args.sfg_vars."

    
    # Prepare dataframe columns
    columns = ['lat', 'lon'] + \
        args.atms_vars_per_obs + \
        [f'{atms_var}-{i}' for i in range(N_OBS_CHANNELS) for atms_var in args.atms_vars_per_channel]
    if args.bfg_vars is not None:
        columns += args.bfg_vars
    if args.sfg_vars is not None:
        columns += [f'{sfg_var}-{i}' for i in range(N_MODEL_LEVELS) for sfg_var in args.sfg_vars]
    if args.sfg_vars_integrate is not None:
        columns += [f'{sfg_var}-integrated' for sfg_var in args.sfg_vars_integrate]
    if args.bfg_bilinear_vars is not None:
        columns += [f'{bfg_var}-bilinear' for bfg_var in args.bfg_bilinear_vars]
    if args.sfg_bilinear_vars is not None:
        columns += [f'{sfg_var}-bilinear-{i}' for i in range(N_MODEL_LEVELS) for sfg_var in args.sfg_bilinear_vars]
        
    if args.get_crtm_preds:
        assert 'Observation' in args.atms_vars_per_channel, \
        f"'Observation' must be in args.atms_vars_per_channel with {args.get_crtm_preds=}."
        assert 'Obs_Minus_Forecast_adjusted' in args.atms_vars_per_channel, \
        f"''Obs_Minus_Forecast_adjusted' must be in args.atms_vars_per_channel with {args.get_crtm_preds=}."
        columns += [f'CRTM-{i}' for i in range(N_OBS_CHANNELS)]


    for (date, hour) in datehours:
        timefolder = f'{date.year}{date.month:02}{date.day:02}{hour:02}'
        
        if args.analysis_model_state:
            # If using analysis model states, get bfg and sfg from fhr00 of the next time folder
            # and _anl ATMS file
            next_datetime = get_next_datetime(date.year, date.month, date.day, hour)
            next_timefolder = f"{next_datetime.year}{next_datetime.month:02d}{next_datetime.day:02d}{next_datetime.hour:02d}"
            sfg_file = osp.join(osp.join(args.original_dir, next_timefolder, f'sfg_{next_timefolder}_fhr00_control'))
            bfg_file = osp.join(osp.join(args.original_dir, next_timefolder, f'bfg_{next_timefolder}_fhr00_control'))
            atms_file = osp.join(args.original_dir, timefolder, f'gsi/diag_atms_{args.atms_satellite}_anl.{timefolder}_control.nc4')
            
        else:
            # If using forecast model states, get bfg and sfg from fhr06 of the current time folder
            # and _ges ATMS file
            sfg_file = osp.join(osp.join(args.original_dir, timefolder, f'sfg_{timefolder}_fhr06_control'))
            bfg_file = osp.join(osp.join(args.original_dir, timefolder, f'bfg_{timefolder}_fhr06_control'))
            atms_file = osp.join(args.original_dir, timefolder, f'gsi/diag_atms_{args.atms_satellite}_ges.{timefolder}_control.nc4')
        
        # Make a dataframe for the timefolder
        df = pd.DataFrame(columns=columns)
        
        try:
            # Open all files for the timefolder
            sfg_data = open_xr(sfg_file, squeeze='time', verbose=args.verbose)
            bfg_data = open_xr(bfg_file, squeeze='time', verbose=args.verbose)
            atms_data = open_xr(atms_file, squeeze=None, verbose=args.verbose)

            # Get lats and lons from ATMS data (only use the first channel)
            lats = xr.DataArray(atms_data['Latitude'].values.reshape(-1, N_OBS_CHANNELS)[:,0], dims='points')
            lons = xr.DataArray(atms_data['Longitude'].values.reshape(-1, N_OBS_CHANNELS)[:,0], dims='points')
            df['lat'] = lats
            df['lon'] = lons

            # Use nearest neighbor interpolation to get variables from sfg and bfg files
            if args.sfg_vars is not None:
                sfg_vals = sfg_data.sel(
                    grid_yt=lats,
                    grid_xt=lons,
                    method='nearest'
                )[args.sfg_vars]

                # Add sfg_vars to df (1 value at each model level)
                sfg_array = convert_to_array(sfg_vals, nickname='sfg', verbose=args.verbose)
                for i, sfg_var in enumerate(args.sfg_vars):
                    df[[f'{sfg_var}-{j}' for j in range(N_MODEL_LEVELS)]] = \
                        np.transpose(sfg_array[i])

                # Add sfg_vars_integrated to df (1 value per obs)
                if args.sfg_vars_integrate is not None:
                    for i, sfg_var in enumerate(args.sfg_vars_integrate):
                        feature_vals = df[[f'{sfg_var}-{j}' for j in range(N_MODEL_LEVELS)]]
                        df[f'{sfg_var}-integrated'] = np.trapezoid(feature_vals, PRESSURES)
            
            if args.bfg_vars is not None:
                bfg_vals = bfg_data.sel(
                    grid_yt=lats,
                    grid_xt=lons,
                    method='nearest'
                )[args.bfg_vars]

                # Add bfg_vars to df
                bfg_array = convert_to_array(bfg_vals, nickname='bfg', verbose=args.verbose)
                df[args.bfg_vars] = np.transpose(bfg_array)

            # Use bilinear interpolation to get bilinear_vars from sfg and bfg files
            if args.sfg_bilinear_vars is not None:
                sfg_bilinear_vals = sfg_data.interp(
                    grid_yt=lats,
                    grid_xt=lons, 
                    method='linear'
                )[args.sfg_bilinear_vars]

                # Add sfg_bilinear_vars to df (at all model levels)
                sfg_bilinear_array = convert_to_array(sfg_bilinear_vals, nickname='sfg_bilinear', verbose=args.verbose)
                for i, sfg_var in enumerate(args.sfg_bilinear_vars):
                    df[[f'{sfg_var}-bilinear-{j}' for j in range(N_MODEL_LEVELS)]] = \
                        np.transpose(sfg_bilinear_array[i])


            if args.bfg_bilinear_vars is not None:
                bfg_bilinear_vals = bfg_data.interp(
                    grid_yt=lats,
                    grid_xt=lons, 
                    method='linear'
                )[args.bfg_bilinear_vars]

                # Add bfg_bilinear_vars to df
                bfg_bilinear_array = convert_to_array(bfg_bilinear_vals, nickname='bfg_bilinear', verbose=args.verbose)
                df[[f'{bfg_var}-bilinear' for bfg_var in args.bfg_bilinear_vars]] = np.transpose(bfg_bilinear_array)


            # Add atms_vars_per_obs to df (only use first channel)
            for atms_var in args.atms_vars_per_obs:
                df[atms_var] = \
                    atms_data[atms_var].values.reshape(-1, N_OBS_CHANNELS)[:,0]

            # Add atms_vars_per_channel to df (use all channels)
            for atms_var in args.atms_vars_per_channel:
                df[[f'{atms_var}-{i}' for i in range(N_OBS_CHANNELS)]] = \
                    atms_data[atms_var].values.reshape(-1, N_OBS_CHANNELS)
            
            # Add CRTM predictions to df
            if args.get_crtm_preds:
                for i in range(N_OBS_CHANNELS):
                    df[f'CRTM-{i}'] = df[f'Observation-{i}'] - df[f'Obs_Minus_Forecast_adjusted-{i}']

            if args.verbose:
                print(f'Done. Dataframe has shape {df.shape}')

            # Save df to parquet file
            output_filename = osp.join(args.preprocessed_dir, f'{timefolder}.parquet')
            if args.verbose:
                print(f'Saving valid observations to dataframe to {output_filename}...', end='')
            df.to_parquet(output_filename)
            if args.verbose:
                print(f'Done.')
                print(df)
            
            print(output_filename)

        except Exception as error:
            print(f'Error on {timefolder}: {error}.')
            traceback.print_exc()
        
        

