# (C) 2026 The MITRE Corporation. All Rights Reserved.

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import random_split, DataLoader
from torch.utils.tensorboard import SummaryWriter

import argparse
from datetime import datetime
import os.path as osp
import os
import math
import yaml
from tqdm import tqdm

from deep_obs.datasets import ATMSPredictionDataset, parse_features
from deep_obs.models import H_MLP, H_ResidualMLP, count_parameters


def train(args, model, device, train_loader, optimizer, writer, epoch):
    model.train()
    n_batches = len(train_loader)
    for batch_idx, (x, y) in tqdm(enumerate(train_loader), disable=not args.verbose):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        y_hat = model(x)
        loss = F.mse_loss(y_hat, y, reduction='sum')
        loss.backward()
        optimizer.step()
        writer.add_scalar("Loss/train", loss.item() / len(y), epoch + batch_idx / n_batches)
        if args.verbose and batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(x), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))
            if args.dry_run:
                break
    return


def validate(args, model, device, val_loader, writer, epoch):
    model.eval()
    n_batches = len(val_loader)
    total_loss = 0
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(val_loader):
            x, y = x.to(device), y.to(device)
            y_hat = model(x)
            loss = F.mse_loss(y_hat, y, reduction='sum')
            writer.add_scalar("Loss/val", loss.item() / len(y), epoch + batch_idx / n_batches)  
            total_loss += loss.item()
            if args.dry_run:
                break
    return total_loss


def init_arguments():
    parser = argparse.ArgumentParser(description='Script for training an H operator'
            'that predicts ATMs values from bfg/sfg values. '
            'Data is assumed to be preprocessed and model'
            'is a MLP with a customizable number of hidden layers.')
    parser.add_argument('--preprocessed_dir', '-pd', 
                        help="Directory with preprocessed data.", required=True)
    parser.add_argument('--config', '-c', help="Config with train and test parameters.", 
                        required=True)
    parser.add_argument('--run_name', '-n', help="Name of output directory.",
                        required=True)
    parser.add_argument('--data_config_dir', '-dc', required=True, 
                        help="Name of folder with config information about the data, " \
                        "including train_data_file and means_and_stedevs_file.")
    parser.add_argument('--train_data_file', '-tf', default='config_1_80.0_train.csv', 
                        help="Name of file with info about the samples to train on in data_config_dir.")
    parser.add_argument('--means_and_stdevs_file', default='config_1_80.0_means_and_stdevs.csv',
                        help="Name of file with means and standard deviations in the data_config_dir.")
    parser.add_argument('--model_levels', nargs='*', default=list(range(127)),
                        help="Model levels used for input features in sfg files.")
    parser.add_argument('--channels', nargs='*', default=list(range(22)),
                        help="Channels used in the ATMS sensor.")
    parser.add_argument('--filetype', '-f', default='parquet', choices=['parquet', 'numpy'], 
                        help="Format that preprocessed files are stored in. \
                            Choices are parquet (pandas dataframe) or numpy (numpy records).")
    parser.add_argument('--load_files_to_memory', default=True, action=argparse.BooleanOptionalAction,
                        help="Whether to load all files to memory during training and testing. " \
                        "Makes training more efficient, but requires more (CPU) memory.")
    parser.add_argument('--n_workers', type=int, default=64,
                        help="Number of workers in the dataloader.")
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

    # Get run_name and make checkpoints directory
    if not osp.exists(osp.join(args.base_run_dir, args.run_name)):
        run_name = args.run_name
    else:
        run_name = f'{args.run_name}_{str(datetime.now())}'
    run_dir = osp.join(args.base_run_dir, run_name)
    os.makedirs(f'{run_dir}/checkpoints')
    print(f'Saving checkpoints in {run_dir}')

    train_kwargs = {'batch_size': args.batch_size, 'shuffle': True}
    val_kwargs = {'batch_size': args.test_batch_size, 'shuffle': False}
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        cuda_kwargs = {'num_workers': args.n_workers,
                       'pin_memory': True,
                       'shuffle': True,
                       'prefetch_factor': True}
        train_kwargs.update(cuda_kwargs)
        val_kwargs.update(cuda_kwargs)
    else:
        device = torch.device("cpu")

    # Initialize tensorboard to track run
    writer = SummaryWriter(log_dir=f"logs/{run_name}")
    writer.add_text("hyperparameters", str(args))

    input_features = parse_features(args.input_features, args)
    output_features = parse_features(args.output_features, args) 
    train_dataset = ATMSPredictionDataset(preprocessed_dir=args.preprocessed_dir, 
                                          sample_info_file=\
                                            osp.join(args.data_config_dir, args.train_data_file),
                                          means_and_stdevs_file=\
                                            osp.join(args.data_config_dir, args.means_and_stdevs_file),
                                          input_features=input_features,
                                          input_integrate=args.input_integrate if hasattr(args, 'input_integrate') else None,
                                          output_features=output_features,
                                          normalize_inputs=args.normalize_inputs,
                                          normalize_outputs=args.normalize_outputs,
                                          load_files_to_memory=args.load_files_to_memory,
                                          filetype=args.filetype,
                                          )
    val_size = int(args.val_percent / 100. * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])
    train_loader = DataLoader(train_dataset, **train_kwargs)
    val_loader = DataLoader(val_dataset, **val_kwargs)
    print(f'Train dataset has {len(train_dataset):,} samples ({len(train_loader)} batches of size {args.batch_size}).')
    print(f'Validation dataset has {len(val_dataset):,} samples ({len(val_loader)} batches of size {args.test_batch_size}).')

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
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    best_val_loss = math.inf
    epochs_since_best = 0
    assert isinstance(args.patience, int), f"{args.patience=} is not a valid value."
    for epoch in range(1, args.epochs + 1):
        # Train epoch
        print(f'Training epoch {epoch}...', end='')
        train(args, model, device, train_loader, optimizer, writer, epoch)
        print(f'Done.')

        # Validate epoch
        print(f'Validating epoch {epoch}...', end='')
        val_loss = validate(args, model, device, val_loader, writer, epoch)
        print(f'Done.')

        # Save model if needed
        if epoch % args.save_every == 0:
            torch.save(model.state_dict(), f"{run_dir}/checkpoints/epoch_{epoch}.pt") 
        if val_loss < best_val_loss:
            torch.save(model.state_dict(), f"{run_dir}/checkpoints/best_val_loss_{epoch}.pt")
            best_val_loss = val_loss
            epochs_since_best = 0
        else:
            epochs_since_best += 1
        
        # Stop training if the best epoch was more than args.patience epochs ago
        if epochs_since_best > args.patience:
            break

    # Close tensorboard writer
    writer.close()

    