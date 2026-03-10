# (C) 2026 The MITRE Corporation. All Rights Reserved.

import torch
from torch.utils.data import Dataset
import pandas as pd
import os.path as osp
import numpy as np


def parse_features(feature_info, args):
    features = []
    for feature in feature_info:
        if isinstance(feature, list):
            assert len(feature) == 2, f'Expected feature to have length of 2, not {feature=}.'
            assert hasattr(args, feature[1]), f'args does not have attribute: {feature[1]}'
            feature_indices = getattr(args, feature[1])
            features += [f'{feature[0]}-{idx}' for idx in feature_indices]
        else:
            features += [feature]
    return features


class ATMSPredictionDataset(Dataset):
    """
    Custom dataset that retrieves given input, output, and 
    (optionally) auxilliary features from pre-processed 
    .parquet files.
    """

    def __init__(self, 
                 preprocessed_dir,
                 sample_info_file,
                 input_features=['pressfc', 'tmpsfc', 'ugrd10m', 'vgrd10m'] + \
                    [f'{sfg_var} {i}' for sfg_var in ['tmp', 'spfh'] for i in range(127)] + \
                    ['Sat_Zenith_Angle', 'Scan_Angle', 'Sat_Azimuth_Angle'],
                 output_features=[f'CRTM {i}' for i in range(22)],
                 aux_features=None,
                 means_and_stdevs_file=None,
                 normalize_inputs=False,
                 normalize_outputs=False,
                 input_integrate=None,
                 filetype='parquet',
                 load_files_to_memory=False,
                 ):
        """
        Arguments:
            preprocessed_dir (str): directory with all the preprocessed data
            sample_info_file (str): path to file with dataframe that contains the filename
                    and index of each sample
            input_features (List[str]): features to include in input tensor
            input_integrate (dict): information about features to integrate over pressure
                    before including as input. These features will not be normalized.
            output_features (List[str]): features to include in output tensor
            aux_features (List[str]): (optional) features to include in auxilliary
                    dictionary. If None, only input and output features will be
                    returned.
            means_and_stdevs_file (str): path to file with dataframe that contains
                the means and standard deviations of all input and output features
            normalize_inputs (bool): whether to normalize all input variables.
            normalize_outputs (bool): whether to normalize all output variables.
            filetype (str): how the preprocessed files are stored. 
                Choices are parquet (pandas dataframe) or numpy (numpy records).
            load_files_to_memory (bool): whether to load all preprocessed files to
                memory. Requires more (cpu) memory, but makes training significantly
                faster.
        """
        assert osp.exists(sample_info_file), f'Invalid path for {sample_info_file=}.'
        assert filetype in ['parquet', 'numpy'], f'Invalid {filetype=}.'
        if load_files_to_memory:
            assert filetype == 'parquet', \
                f'When load_files_to_memory is True, filetype must be parquet, not {filetype=}.'
        self.sample_info_df = pd.read_csv(sample_info_file, index_col=0)
        self.preprocessed_dir = preprocessed_dir
        self.input_features = input_features
        self.output_features = output_features
        self.aux_features = aux_features
        if normalize_inputs or normalize_outputs:
            assert osp.exists(means_and_stdevs_file), f"Invalid path for {means_and_stdevs_file=}."
            means_df = pd.read_csv(means_and_stdevs_file, index_col=0)
        if normalize_inputs:
            self.input_means = torch.tensor(means_df.loc[input_features, 'mean'].values)\
                .squeeze().to(torch.float32)
            self.input_stdevs = torch.tensor(means_df.loc[input_features, 'stdev'].values)\
                .squeeze().to(torch.float32)
        else:
            self.input_means, self.input_stdevs = None, None
        if normalize_outputs:   
            self.output_means = torch.tensor(means_df.loc[output_features, 'mean'].values)\
                .squeeze().to(torch.float32)
            self.output_stdevs = torch.tensor(means_df.loc[output_features, 'stdev'].values)\
                .squeeze().to(torch.float32)
        else:
            self.output_means, self.output_stdevs = None, None
        self.input_integrate = input_integrate is not None
        if self.input_integrate:
            for key in ['feature_names', 'model_level_indices', 'model_level_pressures']:
                assert key in input_integrate.keys(), f"'{key}' must be specified in input_integrate if not None."
                assert len(input_integrate['model_level_indices']) == len(input_integrate['model_level_pressures']),\
                    f"Length of model_level_indices ({len(input_integrate['model_level_indices'])}) \
                    model_level_pressures ({len(input_integrate['model_level_pressure'])}) \
                    are not equal in input_integrate."
            self.input_integrate_features = input_integrate['feature_names']
            self.model_level_indices = input_integrate['model_level_indices']
            self.pressures = input_integrate['model_level_pressures']
            
        self.filetype = filetype
        self.load_files_to_memory = load_files_to_memory
        if self.load_files_to_memory:
            unique_files = self.sample_info_df['timefolder_file'].unique()
            self.dfs = {}
            for filename in unique_files:
                self.dfs[filename] = pd.read_parquet(osp.join(self.preprocessed_dir, filename))


    def __len__(self):
        return len(self.sample_info_df)


    def get_obs_row(self, obs_idx):
        # Get the dataframe row corresponding to the sample
        filename, idx = self.sample_info_df.loc[obs_idx]
        if self.filetype == 'parquet':
            if self.load_files_to_memory:
                df = self.dfs[filename]
            else:
                df = pd.read_parquet(osp.join(self.preprocessed_dir, filename))
            row = df.loc[idx]            
        else:
            array = np.load(osp.join(self.preprocessed_dir, filename), allow_pickle=True)
            row = array[idx]

        return row, filename, idx


    def __getitem__(self, obs_idx):
        # Get information about the record at obs_idx
        obs_row, filename, idx = self.get_obs_row(obs_idx)

        # Get input and output features for the record
        # If obs_row is a pandas series, get only the values
        if self.filetype == 'parquet':
            input_array =  obs_row[self.input_features].values
            output_array = obs_row[self.output_features].values
        else:
            input_array = obs_row[self.input_features]
            output_array = obs_row[self.output_features]
        input_features = torch.tensor(input_array, dtype=torch.float)
        output_features = torch.tensor(output_array, dtype=torch.float)
        
        # Normalize input and output features as needed
        if self.input_means is not None and self.input_stdevs is not None:
            input_features = (input_features - self.input_means) / self.input_stdevs
        if self.output_means is not None and self.output_stdevs is not None:
            output_features = (output_features - self.output_means) / self.output_stdevs

        # Get integrated input features
        if self.input_integrate:
            integrated_vals = torch.zeros(len(self.input_integrate_features), dtype=torch.float)
            for i, feature in enumerate(self.input_integrate_features):
                feature_vals = obs_row[[f'{feature}-{i}' for i in self.model_level_indices]]
                integrated_vals[i] += np.trapz(feature_vals, self.pressures)
            input_features = torch.cat((input_features, integrated_vals))

        # Get aux features if requested
        if self.aux_features is not None:
            aux_info = {}
            for k in self.aux_features:
                # Add info from obs_row as needed
                if k in obs_row.index:
                    aux_info[k] = [obs_row[k]]
                
                # Add filename and idx as neeed
                elif k == 'filename':
                    aux_info[k] = [filename]
                elif k == 'idx':
                    aux_info[k] = [idx]
                else:
                    exit(f'Invalid aux_feature: {k}')
            
            return input_features, output_features, aux_info
        else:
            return input_features, output_features
    