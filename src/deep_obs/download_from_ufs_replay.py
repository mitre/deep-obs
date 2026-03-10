# (C) 2026 The MITRE Corporation. All Rights Reserved.

import s3fs
from datetime import datetime, timedelta
import os
import os.path as osp
import argparse
import traceback
import ssl


def generate_dates(start_date, end_date, interval_days=3, min_date=None, 
                   max_date=None):
    '''
    Function that creates a list of dates every interval_days from 
    start_date to end_date, excluding dates before min_date and after max_date.
    Args:
        - start_date (datetime): day to start generating from
        - end_date (datetime): day to stop generating
        - interval_days (int): number of days between each element
        - min_date (datetime): (optional) exclude dates before this date
        - max_date (datetime): (optional) exclude dates after this date

    Returns:
        - dates (List[datetimes]): list of dates that meet the given criteria
    '''
    if min_date is None:
        min_date = start_date
    else:
        min_date = datetime(*min_date)
    if max_date is None:
        max_date = end_date
    else:
        max_date = datetime(*max_date)
    
    # Cycle through dates. Start with start_date
    # instead of min_date to be consistent with
    # other runs with the same start_date and end_date
    dates = []
    current_date = start_date
    num_days = (end_date - start_date).days
    for _ in range(0, num_days, interval_days):
        if current_date >= min_date and current_date <= max_date:
            dates.append(current_date)
        current_date += timedelta(days=interval_days)

    return dates


def get_next_datetime(year, month, day, hour):
    """
    Calculates the date and time 6 hours after the given input.

    Args:
        year (int): The year.
        month (int): The month (1-12).
        day (int): The day of the month (1-31).
        hour (int): The hour (0-23).

    Returns:
        datetime: A datetime object representing the time 6 hours later.
    """
    original_datetime = datetime(year, month, day, hour)
    six_hours_later = original_datetime + timedelta(hours=6)
    return six_hours_later


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Script for downloading a specified set of files from the "\
            "AWS UFS replay repository for specified days and times. Includes an "\
            "option to download files every few days, instead of every day.")
    parser.add_argument('--dest_dir', help="Path to local directory where data " \
                        "will be saved.", required=True)
    parser.add_argument('--start_date', type=int, nargs=3, default=[2022, 1, 1], 
                        help="Date to start downloading data.")
    parser.add_argument('--end_date', type=int, nargs=3, default=[2022, 12, 31],
                        help="Date to stop downloading data.")
    parser.add_argument('--hours', type=int, nargs='+', default=[0, 6, 12, 18],
                        help="Hours to download data. By default, we use all 4" \
                            "available hours per day.")
    parser.add_argument('--interval_days', type=int, default=3, 
                        help="Determines the number of days to skip between " \
                        "valid days. (e.g., 3 means data will be downloaded every 3 days)." \
                        "Note: we download from all --hours on valid days.")
    parser.add_argument('--min_date', type=int, nargs=3, default=None, 
                        help="Optional argument to allow parallelization. " \
                        "Script will skip downloading data from data before this day.")
    parser.add_argument('--max_date', type=int, nargs=3, default=None,
                        help="Optional argument to allow parallelization. " \
                        "Script will skip downloading data after this day.")
    parser.add_argument('--file_formats', nargs='+', default=[
        'bfg_{}_fhr06_control',
        'sfg_{}_fhr06_control',
        'gsi/diag_atms_npp_ges.{}_control.nc4'
    ], help="Format of files to download. By default we download the bfg and sfg" \
        "files for fhr06 along with the two ATMs files from GSI.")
    parser.add_argument('--skip_existing', action=argparse.BooleanOptionalAction, default=True,
                        help="Whether to skip downloading files if destination file already exists.")
    parser.add_argument('--verbose', action=argparse.BooleanOptionalAction, default=True,
                        help="Whether to print status updates.")
    args = parser.parse_args()

    if not osp.exists(args.dest_dir):
        os.makedirs(args.dest_dir)

    # Get dates that we will download data for
    dates = generate_dates(datetime(*args.start_date), datetime(*args.end_date), 
                           interval_days=args.interval_days, 
                           min_date=args.min_date, max_date=args.max_date)
    if args.verbose:
        print(f"Downloading data at these hours {args.hours} for the following dates.")
        for date in dates:
            print(date.date())
    
    # Cycle through valid dates and hours and download all files for each
    s3 = s3fs.S3FileSystem(
        anon=True,
        skip_instance_cache=True,
        client_kwargs={'endpoint_url': 'https://s3.amazonaws.com', 'region_name': 'us-east-1'}
    )
    for date in dates:
        for hour in args.hours:
            timefolder = f'{date.year}{date.month:02}{date.day:02}{hour:02}'
            os.makedirs(osp.join(args.dest_dir, timefolder, 'gsi'), exist_ok=True)
            for file_format in args.file_formats:
                file_name = file_format.format(timefolder)
                src_path = f'noaa-ufs-gefsv13replay-pds/{date.year}/{date.month:02}/{timefolder}/{file_name}'
                dst_path = osp.join(args.dest_dir, timefolder, file_name)

                # Skip donwloading the file if the dst_path already exists
                if not osp.exists(dst_path) or not args.skip_existing:
                    try:
                        if args.verbose:
                            print(f'Copying {src_path} to {dst_path}')
                        s3.get(src_path, dst_path)
                            
                    except Exception as e:
                        # Immediately fail if there's an SSL error
                        if isinstance(e, ssl.SSLError) or isinstance(getattr(e, '__cause__', None), ssl.SSLError):
                            raise
                        print(f'ERROR: {src_path}')
                        print(traceback.format_exc())
                else:
                    if args.verbose:
                        print(f'{dst_path} already exists.')