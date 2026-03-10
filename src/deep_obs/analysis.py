# (C) 2026 The MITRE Corporation. All Rights Reserved.

from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch
import os.path as osp
import seaborn as sns
from mpl_toolkits.basemap import Basemap
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.gridspec import GridSpec


def get_unnormalized_results(results_dir, means_and_stdevs_file, output_features, 
        get_aux_info=False):

    # Load ys and y_hats
    ys_file = osp.join(results_dir, 'ys.pt')
    y_hats_file = osp.join(results_dir, 'y_hats.pt')
    ys = torch.load(ys_file, map_location=torch.device('cpu') )
    y_hats = torch.load(y_hats_file, map_location=torch.device('cpu'))

    if means_and_stdevs_file is not None:
        # Get means and stdevs of outputs
        means_df = pd.read_csv(means_and_stdevs_file, index_col=0)
        output_means = means_df.loc[output_features, 'mean'].values
        output_stdevs = means_df.loc[output_features, 'stdev'].values

        # De-normalize ys and y_hats
        ys = (ys * output_stdevs) + output_means
        y_hats = (y_hats * output_stdevs) + output_means

    # Compute diferences
    diffs = y_hats - ys

    if get_aux_info:
        aux_info = pd.read_csv(osp.join(results_dir, 'aux_info.csv'), index_col=0)
        
        # Clean some columns
        # clw_obs = 1000. is NaN
        aux_info.loc[aux_info['clw_obs'] == 1000, 'clw_obs'] = np.nan

        # Extract surface type from integer land variable
        if 'land' in aux_info.columns:
            aux_info['Surface Type'] = aux_info['land'].replace({0: 'Ocean', 1: 'Land', 2: 'Ice'})

        # Extract timefolder form filename
        aux_info['timefolder'] = aux_info['filename'].str.rsplit('.', n=1).str[0]

        return ys, y_hats, diffs, aux_info
    else:
        return ys, y_hats, diffs


def plot_on_geo(ax, run_df, plot_vals, vmin=None, vmax=None, cbar_ax=None, cbar_horizontal=True, title=None):
    scatter = ax.scatter(run_df['lon'], run_df['lat'], 
            c=plot_vals, 
            s=1, cmap='viridis', transform=ccrs.PlateCarree(),
            vmin=vmin, vmax=vmax 
            )
    # Add coastlines and gridlines
    ax.add_feature(cfeature.COASTLINE, linewidth=1)
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    if cbar_ax is not None:
        plt.colorbar(scatter, orientation='horizontal' if cbar_horizontal else 'vertical', ax=cbar_ax)
    if title is not None:
        ax.set_title(title)
    return None
