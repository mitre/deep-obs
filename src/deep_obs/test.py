# (C) 2026 The MITRE Corporation. All Rights Reserved.

import torch
from torch.utils.data import DataLoader

import argparse
import os.path as osp
import os
import yaml
from tqdm import tqdm
import re
import pandas as pd

from deep_obs.datasets import ATMSPredictionDataset, parse_features
from deep_obs.models import H_MLP, H_ResidualMLP, count_parameters


def test(args, model, device, test_loader):
    model.eval()
    ys, y_hats = None, None
    aux_infos = None
    with torch.no_grad():
        for x, y, aux_info in tqdm(test_loader, disable=not args.verbose):
            # Feed x to model and extract y_hat
            x, y = x.to(device), y.to(device)
            y_hat = model(x)
            
            # Concatenate y to ys and y_hat to y_hats
            ys = torch.concat([ys, y]) if ys is not None else y
            y_hats = torch.concat([y_hats, y_hat]) if y_hats is not None else y_hat

            # Extract auxilliary info and concatenate to aux_infos
            aux_info_processed = {}
            for key, value in aux_info.items():
                value = value[0]
                if isinstance(value, torch.Tensor):
                    aux_info_processed[key] = value.tolist()
                else:
                    aux_info_processed[key] = value
            aux_info = pd.DataFrame.from_dict(aux_info_processed)
            aux_infos = pd.concat([aux_infos, aux_info]) if aux_infos is not None else aux_info

            # Break if dry run
            if args.dry_run:
                break

    # Reset index to avoid the index only being in the range(0, batch_size -1)
    aux_infos.index = range(len(aux_infos))

    return ys, y_hats, aux_infos


def init_arguments():
    parser = argparse.ArgumentParser(description='Script for testing an H operator'
            'that predicts ATMs values from bfg/sfg values. '
            'Data is assumed to be preprocessed and model'
            'is a MLP with a customizable number of hidden layers.')
    parser.add_argument('--preprocessed_dir', '-pd', help="Directory with pre-processed data.", 
                        required=True)
    parser.add_argument('--config', '-c', help="Config with train and test parameters "
                        "(eg, configs/atms_predictor/all_model_levels.yaml)", required=True)
    parser.add_argument('--run_name', '-n', help="Name of output directory.",
                        required=True)
    parser.add_argument('--results_dir', default='results', 
                        help="Name of directory within run_dir to store results in.")
    parser.add_argument('--weights_file', '-wf', default=None, help="Name of file" \
                        "in checkpoints directory with weights to use for testing. " \
                        "If None, will use the last epoch with best_val_loss "
                        "in the checkpoints dir.")
    parser.add_argument('--data_config_dir', '-dc', required=True, 
                        help="Name of folder with config information about the data." \
                        "including test_data_file and means_and_stedevs_file.")
    parser.add_argument('--test_data_file', '-tf', default='config_1_80.0_test.csv', 
                        help="Name of the file with info about the samples to test.")
    parser.add_argument('--test_data_file_abs', '-ta', default=False, 
                        action=argparse.BooleanOptionalAction,
                        help="Whether the path given in test_data_file is an absolute path." \
                        "If True, test_data_file is assumed to be a full path. If False, " \
                        "test_data_file is assumed to be in data_config_dir.")
    parser.add_argument('--means_and_stdevs_file', default='config_1_80.0_means_and_stdevs.csv',
                        help="Name of file with means and standard deviations in the data_config_dir.")
    parser.add_argument('--aux_features', nargs='+', default=['lat', 'lon', 'filename', 'Obs_Time', 'land-bilinear', 'clw_obs'],
                        help='Features to output as auxilliary info for analysis.')
    parser.add_argument('--model_levels', nargs='*', default=list(range(127)),
                        help="Model levels used for input features in sfg files.")
    parser.add_argument('--channels', nargs='*', default=list(range(22)),
                        help="Channels used in the ATMS sensor.")
    parser.add_argument('--n_workers', type=int, default=64,
                        help="Number of workers in the dataloader.")
    parser.add_argument('--filetype', '-f', default='parquet', choices=['parquet', 'numpy'], 
                        help="Format that preprocessed files are stored in. \
                            Choices are parquet (pandas dataframe) or numpy (numpy records).")
    parser.add_argument('--load_files_to_memory', default=True, action=argparse.BooleanOptionalAction,
                        help="Whether to load all files to memory during training and testing. " \
                        "Makes training more efficient, but requires more (CPU) memory.")
    parser.add_argument('--dry_run', action=argparse.BooleanOptionalAction, default=False,
                        help="Whether to run an example with just one batch.")
    parser.add_argument('--verbose', action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    # Add arguments from config file
    with open(args.config, 'r') as file:
        yaml_data = yaml.safe_load(file)
    for key, value in yaml_data.items():
        setattr(args, key, value)

    # Print all arguments
    for arg, value in vars(args).items():
        print(f"{arg}: {value}")
    
    return args

if __name__ == '__main__':
    # Initialize arguments
    args = init_arguments()

    torch.manual_seed(args.seed)

    # Get run_dir
    run_dir = osp.join(args.base_run_dir, args.run_name)
    print(f'{run_dir=}')

    # Get weights_file
    if args.weights_file is None:
        # If weights_file is not specified, find the last epoch with best_val_loss prefix
        largest_epoch, largest_epoch_file = 0, None
        for filename in os.listdir(osp.join(run_dir, 'checkpoints')):
            match = re.match(r"best_val_loss_(\d+).pt", filename)
            if match:
                # Extract the epoch number from the filename
                epoch = int(match.group(1))
                # Update the largest epoch and corresponding filename
                if epoch > largest_epoch:
                    largest_epoch = epoch
                    largest_epoch_file = filename
        weights_file = largest_epoch_file
    else:
        weights_file = args.weights_file
    full_weights_file = osp.join(run_dir, 'checkpoints', weights_file)
    assert osp.exists(full_weights_file), f'{full_weights_file=} does not exist.'
    print(f'Using weights from {full_weights_file}.')

    # Make results dir
    results_name = osp.splitext(weights_file)[0]
    results_dir = osp.join(run_dir, args.results_dir, results_name)
    if osp.exists(results_dir):
        print(f'WARNING: {results_dir=} already exists.')
    else:
        os.makedirs(results_dir)
    print(f'Saving results to {results_dir=}')

    test_kwargs = {'batch_size': args.test_batch_size}
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        cuda_kwargs = {'num_workers': args.n_workers,
                       'pin_memory': True
                       }
        test_kwargs.update(cuda_kwargs)
    else:
        device = torch.device("cpu")

    # Get data
    sample_info_file = args.test_data_file if args.test_data_file_abs \
        else osp.join(args.data_config_dir, args.test_data_file)
    means_and_stdevs_file = osp.join(args.data_config_dir, args.means_and_stdevs_file)
    print(f'Using samples in {args.preprocessed_dir} as specified in {sample_info_file}.')
    print(f'Tracking auxilliary features: {args.aux_features}')
    input_features = parse_features(args.input_features, args)
    output_features = parse_features(args.output_features, args)
    test_dataset = ATMSPredictionDataset(preprocessed_dir=args.preprocessed_dir, 
                                        sample_info_file=sample_info_file,
                                        means_and_stdevs_file=means_and_stdevs_file,
                                        input_features=input_features, 
                                        input_integrate=args.input_integrate if hasattr(args, 'input_integrate') else None,
                                        output_features=output_features,
                                        aux_features=args.aux_features,
                                        normalize_inputs=args.normalize_inputs,
                                        normalize_outputs=args.normalize_outputs,
                                        load_files_to_memory=args.load_files_to_memory,
                                        filetype=args.filetype,
                                    )
    test_loader = DataLoader(test_dataset, **test_kwargs)
    print(f'Test dataset has {len(test_dataset):,} samples ({len(test_loader)} batches of size {args.test_batch_size}).')

    # Get model
    if hasattr(args, 'input_integrate'):
        n_input = len(input_features) + len(args.input_integrate['feature_names'])
    else:
        n_input = len(input_features)

    # Get model
    if args.model_arch == 'MLP':
        model = H_MLP(input_dim=n_input, output_dim=len(output_features), 
                  n_hidden=args.hidden_layers, batch_norm=args.batch_norm)
    elif args.model_arch == 'ResidualMLP':
        model = H_ResidualMLP(input_dim=n_input, output_dim=len(output_features),
                    hidden_dim=args.hidden_dim, n_blocks=args.n_blocks, 
                    n_layers_per_block=args.n_layers_per_block)
    else:
        exit(f'Undefined {args.model_arch=}')
    print(model)
    print(f'Model has {count_parameters(model):,} weights')
    model = model.to(device)
    
    # Load weights from weights_file
    print(f'Loading weights from {weights_file}...', end='')
    model.load_state_dict(torch.load(full_weights_file, map_location=torch.device(device)))
    print('Done.')

    # Test model
    print(f'Testing model...', end='')
    ys, y_hats, aux_info = test(args, model, device, test_loader)
    print(f'Done.')

    # Save results
    print(f'Saving ys, y_hats, and auxillary info in {results_dir}...', end='')
    torch.save(ys, osp.join(results_dir, 'ys.pt'))
    torch.save(y_hats, osp.join(results_dir, 'y_hats.pt'))
    aux_info.to_csv(osp.join(results_dir, 'aux_info.csv'))
    print(f'Done.')