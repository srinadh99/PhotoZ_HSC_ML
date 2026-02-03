"""
photoz_utils.py

This file is largely framework-agnostic (numpy/pandas/scikit-learn) and does not
depend on TensorFlow. Your original code is preserved, with a few small fixes
to make it import/run cleanly in a PyTorch-only environment:
- missing imports (defaultdict)
- uses pd.read_csv where appropriate
- uses np.nan instead of undefined `nan`
- fixes the optional `errors=True` branch in clean_photoz_data

All metric definitions remain the same as your original.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
from tabulate import tabulate
from collections import defaultdict

from sklearn.model_selection import train_test_split
from astropy.stats import biweight_location, biweight_midvariance
from scipy.stats import median_abs_deviation
from sklearn.metrics import mean_squared_error
import math


# DATA PREPROCESSING #

def import_photoz_data(path=None, version=None):
    """
    Import the data table of band magnitudes and spectroscopic redshift. Must
    provide a full path to data or the data version. Returns the raw loaded
    dataset as a DataFrame.

    path: str
        Full path. Dataset must have the original column names on retrieval from
        the HSC database. Takes precedence over version when both are provided.
    version: int
        Version number. Dataset must have the original column names on retrieval
        from the HSC database. Automatically fills out the pathname for you,
        assuming the data has been named correctly.
    """

    if (path is not None):
        pathname = path
    elif (version is not None):
        pathname = '/data/HSC/v' + str(version)
    else:
        sys.exit("Must provide a full path to data or the data version.")
    df = pd.read_csv(pathname)
    return df


def clean_photoz_data(df, errors=False, filters=None, scaled=False):
    """
    Clean the imported dataset. Columns are the band magnitudes, spectroscopic
    redshift, and optionally spectroscopic redshift error. Returns the cleaned
    dataset with specified cuts and NA filtering as a DataFrame.

    df: DataFrame
        Non-cleaned dataframe of photo-z data. Dataset must have the original
        column names on retrieval from the HSC database.
    errors: bool
        Whether to add error column 'specz_err' in the dataframe. Can be used
        later for probabilistic/interval redshift estimation.
    filters: list[int]
        List of ints corresponding to the filters to use. The filters.md file
        contains the list of the applicable filters. If None, no cuts applied.
    scaled: bool
        Whether to scale the magnitude data, min-max across all bands.
    """

    # DEFINE CUTS
    cut_1 = (df['specz_redshift'] < 4)
    cut_2 = (df['specz_redshift'] > 0.01)

    # These cuts require the error column to exist; guard in case it doesn't.
    if 'specz_redshift_err' in df.columns:
        cut_3 = (0 < df['specz_redshift_err']) & (df['specz_redshift_err'] < 1)
        cut_4 = df['specz_redshift_err'] < 0.005*(1+df['specz_redshift'])
    else:
        cut_3 = True
        cut_4 = True

    cut_5 = (df['g_cmodel_mag'] > 0) & (df['g_cmodel_mag'] < 50)   \
            & (df['r_cmodel_mag'] > 0) & (df['r_cmodel_mag'] < 50) \
            & (df['i_cmodel_mag'] > 0) & (df['i_cmodel_mag'] < 50) \
            & (df['z_cmodel_mag'] > 0) & (df['z_cmodel_mag'] < 50) \
            & (df['y_cmodel_mag'] > 0) & (df['y_cmodel_mag'] < 50)

    # PERFORM CUTS
    if (filters is not None):
        cuts = (cut_1 if 1 in filters else True)    \
                & (cut_2 if 2 in filters else True) \
                & (cut_3 if 3 in filters else True) \
                & (cut_4 if 4 in filters else True) \
                & (cut_5 if 5 in filters else True)
        df = df[cuts]

    # NA CUTS
    df = df.replace([-99., -99.9, np.inf], np.nan)
    df = df.dropna()

    # SELECT COLUMNS
    cols = ['g_cmodel_mag', 'r_cmodel_mag', 'i_cmodel_mag', 'z_cmodel_mag', 'y_cmodel_mag', 'specz_redshift']
    if errors and 'specz_redshift_err' in df.columns:
        cols.append('specz_redshift_err')

    df = df[cols]

    # RENAME
    rename_map = {
        'g_cmodel_mag': 'g_mag',
        'r_cmodel_mag': 'r_mag',
        'i_cmodel_mag': 'i_mag',
        'z_cmodel_mag': 'z_mag',
        'y_cmodel_mag': 'y_mag',
        'specz_redshift': 'z_spec',
        'specz_redshift_err': 'z_spec_err',
    }
    df = df.rename(columns=rename_map)

    # NORMALIZATION
    if (scaled):
        X = df[['g_mag', 'r_mag', 'i_mag', 'z_mag', 'y_mag']]
        X_norm = (X - X.values.min()) / (X.values.max() - X.values.min())
        df[['g_mag', 'r_mag', 'i_mag', 'z_mag', 'y_mag']] = X_norm

    return df


def split_photoz_data(df, test_size=0.2):
    """
    Perform a train-test split of the data. Returns tuple of training and test
    datasets.

    df: DataFrame
        The clean dataframe of photo-z data. Columns include five band
        magnitudes, spectroscopic redshift, and optionally spectroscopic
        redshift error.
    test_size: float
        Fractional size of the test set.
    """

    # SELECT INPUTS AND OUTPUTS
    X = df[['g_mag', 'r_mag', 'i_mag', 'z_mag', 'y_mag']]
    z = df['z_spec']

    # SPLIT WITH ERROR
    if ('z_spec_err' in df.columns):
        e = df['z_spec_err']
        X_train, X_test, z_train, z_test, e_train, e_test = train_test_split(X, z, e, test_size=test_size)
        return X_train, X_test, z_train, z_test, e_train, e_test

    # SPLIT WITHOUT ERROR
    X_train, X_test, z_train, z_test = train_test_split(X, z, test_size=test_size)
    return X_train, X_test, z_train, z_test


def filter_nearest_galaxies(input_csv, output_csv):
    """
    Examine the data to filter out duplicates based on their positions. TBD
    """
    tab = pd.read_csv(input_csv)
    tab.to_csv(output_csv, index=False)


def list_duplicates(seq):
    """
    Returns a generator with the value and the counts of each
    non-unique element of the input array.
    """
    tally = defaultdict(list)
    for i, item in enumerate(seq):
        tally[item].append(i)
    return ((key, locs) for key, locs in tally.items() if len(locs) > 1)


def find_duplicate_galaxies(tab, match_name='specz_name'):
    """
    Takes in a data frame and determines which values are duplicates.
    """
    duplicate_gen = list_duplicates(tab[match_name])

    duplicate_bool = np.zeros(len(tab), dtype=bool)   # to indicate the galaxy is duplicate
    use_unique_bool = np.ones(len(tab), dtype=bool)   # to indicate the galaxy to use that is unique

    # iterate over the duplicates and just assign one of them to be the true match to the specz
    for name, ind in duplicate_gen:
        duplicate_bool[ind] = True
        # arbitrarily choose the first duplicate to the T one, set all the others to False
        use_unique_bool[ind[1:]] = False

    return duplicate_bool, use_unique_bool


# POINT ESTIMATE METRICS 

def delz(z_photo, z_spec):
    """
    Returns a vector of residuals/errors in prediction scaled by redshift.
    """
    dz = (z_photo - z_spec) / (1 + z_spec)
    return dz


def calculate_bias(z_photo, z_spec, conventional=False):
    """
    HSC METRIC. Returns a single value. Bias is a measure of center of the
    distribution of prediction errors.
    """
    dz = delz(z_photo, z_spec)
    if (conventional):
        b = np.median(dz)
    else:
        b = biweight_location(dz)
    return b


def calculate_scatter(z_photo, z_spec, conventional=False):
    """
    HSC METRIC. Returns a single value. Scatter is a measure of deviation in the
    distribution of prediction errors.
    """
    dz = delz(z_photo, z_spec)
    if (conventional):
        s = median_abs_deviation(dz, scale='normal')  # normal scale divides MAD by 0.67449
    else:
        s = np.sqrt(biweight_midvariance(dz))
    return s


def calculate_outlier_rate(z_photo, z_spec, conventional=False):
    """
    HSC METRIC. Returns a single value. Outlier rate is the fraction of prediction errors above a certain level.
    """
    dz = delz(z_photo, z_spec)
    if (conventional):
        outlier_scores = abs(dz)
        eta = np.mean(outlier_scores > 0.15)
    else:
        b = calculate_bias(z_photo, z_spec)
        s = calculate_scatter(z_photo, z_spec)
        outlier_scores = abs(dz - b)
        eta = np.mean(outlier_scores > (2 * s))
    return eta


def calculate_loss(z_photo, z_spec):
    """
    HSC METRIC. Returns an array. Loss is accuracy metric defined by HSC.
    """
    dz = delz(z_photo, z_spec)
    gamma = 0.15
    denominator = 1.0 + np.square(dz / gamma)
    L = 1 - 1.0 / denominator
    return L


def calculate_percentage_change(i, j):
    """
    Returns percent increase in some value with respect to j when applying i.
    """
    if i / j == 1:
        return f'{0}%'
    else:
        return '{:.2f}'.format(100 * ((i - j) / j)) + ' %'  # 2 decimal precision


# DENSITY ESTIMATE METRICS

def calculate_PIT(z_photo_vectors, z_spec):
    """
    HSC METRIC. Returns an array. Probability integral transform.
    """
    z_spec = np.array(z_spec)
    z_photo_vectors = np.array(z_photo_vectors)
    length = len(z_photo_vectors[0])
    PIT = np.zeros(len(z_photo_vectors))
    for i in range(len(z_photo_vectors)):
        PIT[i] += len(np.where(z_photo_vectors[i] < z_spec[i])[0]) * 1.0 / length
    return PIT


def calculate_CRPS(z_photo_vectors, z_spec):
    """
    HSC METRIC. Returns an array. Continuous ranked probability score.
    """
    z_spec = np.array(z_spec)
    z_photo_vectors = np.array(z_photo_vectors)
    length = len(z_photo_vectors[0])
    crps = np.zeros(len(z_photo_vectors))
    for i in range(len(z_photo_vectors)):
        for j in range(200):
            z = 4.0 * j / 200
            if z < z_spec[i]:
                crps[i] += ((len(np.where(z_photo_vectors[i] < z)[0]) * 1.0 / length) ** 2) * (4.0 / 200)
            else:
                crps[i] += ((len(np.where(z_photo_vectors[i] < z)[0]) * 1.0 / length - 1) ** 2) * (4.0 / 200)
    return crps


# QUICK VIEW FUNCTIONS 

def get_point_metrics(z_photo, z_spec, binned=False):
    """
    Get a dataframe of the point estimate metrics given predictions.
    """
    # CREATE BINS
    if (binned):
        bins = pd.cut(z_spec, bins=np.linspace(0, 4, 21))
    else:
        bins = pd.cut(z_spec, bins=np.linspace(0, 4, 2))
    true_grouped = z_spec.groupby(bins)
    pred_grouped = z_photo.groupby(bins)

    # METRICS PER BIN
    metrics_list = []
    for zspec_bin in true_grouped.groups:

        # GET BIN'S PREDICTIONS
        binned_z_true = true_grouped.get_group(zspec_bin)
        binned_z_pred = pred_grouped.get_group(zspec_bin)

        # BASIC STATISTICS
        count = len(binned_z_true)
        L = np.mean(calculate_loss(binned_z_pred, binned_z_true))

        # BIWEIGHT
        bias_bw = calculate_bias(binned_z_pred, binned_z_true)
        scatter_bw = calculate_scatter(binned_z_pred, binned_z_true)
        outlier_bw = calculate_outlier_rate(binned_z_pred, binned_z_true)

        # CONVENTIONAL
        bias_conv = calculate_bias(binned_z_pred, binned_z_true, conventional=True)
        scatter_conv = calculate_scatter(binned_z_pred, binned_z_true, conventional=True)
        outlier_conv = calculate_outlier_rate(binned_z_pred, binned_z_true, conventional=True)

        # MSE
        mse = mean_squared_error(binned_z_true, binned_z_pred)

        # ADD TO ROW
        metrics_list.append([
            zspec_bin, count, L, bias_bw, bias_conv,
            scatter_bw, scatter_conv, outlier_bw, outlier_conv, mse
        ])

    # DATAFRAME CONVERSION
    metrics_df = pd.DataFrame(metrics_list, columns=[
        'zspec_bin', 'count', 'L', 'bias_bw', 'bias_conv',
        'scatter_bw', 'scatter_conv', 'outlier_bw', 'outlier_conv', 'mse'
    ])
    return metrics_df


def get_density_metrics(z_photo_vectors, z_spec):
    """
    Get a dataframe of the PIT and CRPS given predictions.
    """
    galaxies = z_spec.index
    PIT = calculate_PIT(z_photo_vectors, z_spec)
    CRPS = calculate_CRPS(z_photo_vectors, z_spec)
    metrics_df = pd.DataFrame({'galaxy': galaxies, 'PIT': PIT, 'CRPS': CRPS})
    return metrics_df


# PLOTTING FUNCTIONS 

def plot_predictions(z_photo, z_spec):
    """
    Plot predicted vs. true redshifts.
    """
    sns.set(rc={'figure.figsize': (10, 10)})

    sns.histplot(x=z_spec, y=z_photo, cmap='viridis', cbar=True)
    sns.lineplot(x=[0, 4], y=[0, 4])
    plt.xlabel('True redshift')
    plt.ylabel('Predicted redshift')


def plot_point_metrics(metrics):
    """
    Plot binned metrics.
    """
    sns.set(rc={'figure.figsize': (18, 8), 'lines.markersize': 10})
    bin_lefts = metrics['zspec_bin'].apply(lambda x: x.left)
    sns.lineplot(x=[0, 4], y=[0, 0], linewidth=2, color='black')
    sns.scatterplot(x=bin_lefts, y=metrics['bias_bw'], marker='.', edgecolor='none', label='bias')
    sns.scatterplot(x=bin_lefts, y=metrics['bias_conv'], marker='.', facecolors='none', edgecolor='black')
    sns.scatterplot(x=bin_lefts, y=metrics['scatter_bw'], marker="s", edgecolor='none', label='scatter')
    sns.scatterplot(x=bin_lefts, y=metrics['scatter_conv'], marker="s", facecolors='none', edgecolor='black')
    sns.scatterplot(x=bin_lefts, y=metrics['outlier_bw'], marker="v", edgecolor='none', label='outlier')
    sns.scatterplot(x=bin_lefts, y=metrics['outlier_conv'], marker="v", facecolors='none', edgecolor='black')
    sns.scatterplot(x=bin_lefts, y=metrics['L'], marker='x', label="loss", linewidth=4)
    plt.xlabel('Redshift')
    plt.ylabel('Statistic value')


def plot_density_metrics(metrics):
    """
    Plot density metrics.
    """
    sns.set(rc={'figure.figsize': (18, 8), 'lines.markersize': 10})

    PIT = metrics['PIT']
    CRPS = metrics['CRPS']
    fig, axes = plt.subplots(1, 2)
    sns.histplot(PIT, bins=50, ax=axes[0])
    sns.histplot(CRPS, bins=50, ax=axes[1])
    plt.yscale('log')


def compare_point_metrics_scatter(metrics_array, legends, desc, markers, zmax=4, marker_size=130):
    """
    Compare binned point estimate metrics for multiple models.
    """
    index = len(metrics_array)
    sns.set(rc={'figure.figsize': (16, 24), 'lines.markersize': 10})
    plt.suptitle(f'{desc}')
    plt.subplots_adjust(hspace=0.3)
    metrics = ['bias_conv', 'scatter_conv', 'outlier_conv', 'loss', 'mse']
    for i in enumerate(metrics):
        plt.subplot(len(metrics), 1, i[0] + 1)
        for j in range(0, index):
            sns.lineplot(x=[0, zmax], y=[0, 0], linewidth=2, color='black')
            bin_lefts = metrics_array[j]['zspec_bin'].apply(lambda x: x.left)
            sns.scatterplot(
                x=bin_lefts,
                y=metrics_array[j][i[1]],
                marker=markers[j],
                edgecolor='none',
                label=f'{legends[j]}',
                s=marker_size
            )

            plt.xlabel('Redshift', fontsize=18)
            plt.ylabel(f'{metrics[i[0]]}', fontsize=18)
            plt.xticks(fontsize=16)
            plt.yticks(fontsize=16)
            plt.legend(fontsize=16)


def compare_point_metrics_scatter2(metrics_array, legends, metrics=None,
    markers=None, zmax=4, marker_size=130, xlim=None, label_plots=True):
    """
    Compare point metrics with a compact grid layout.
    """
    index = len(metrics_array)

    # assume the metrics are the same as the column names
    if metrics is None:
        metrics = metrics_array[0].columns[1:]
    if markers is None:
        markers = ['o', 'X', 's', 'v', '^', '+', 'd', '*', 'p', 'h', 'X', 'P', 'D']
    fig, axs = plt.subplots(math.ceil(len(metrics) / 2), 2, figsize=(17, 16))
    plt.subplots_adjust(hspace=0.3)

    labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M']
    for i in enumerate(metrics):
        plt.subplot(math.ceil(len(metrics) / 2), 2, i[0] + 1)
        for j in range(0, index):
            sns.lineplot(x=[0, zmax], y=[0, 0], linewidth=2, color='black')
            bin_lefts = (metrics_array[j]).iloc[:, 0].apply(lambda x: x.left)
            bins_rights = (metrics_array[j]).iloc[:, 0].apply(lambda x: x.right)
            bin_center = (bin_lefts + bins_rights) / 2
            sns.scatterplot(
                x=bin_center,
                y=metrics_array[j][i[1]],
                marker=markers[j],
                edgecolor='none',
                label=f'{legends[j]}',
                s=marker_size
            )
            if xlim is not None:
                plt.xlim(xlim)
            else:
                xlim = plt.xlim()

            x_range_mask = (bin_center >= xlim[0]) & (bin_center <= xlim[1])
            y_values = metrics_array[j][i[1]][x_range_mask]
            min_value = np.min(y_values)
            max_value = np.max(y_values)
            delta = max_value - min_value
            plt.ylim(min_value - delta * 0.1, max_value + delta * 0.1)

    if label_plots:
        for i in range(len(metrics)):
            current_ax = axs.flat[i]
            plt.text(-0.25, 0.95, labels[i] + ')', transform=current_ax.transAxes, fontsize=18, weight='bold')

    return fig, axs


def compare_point_metrics_table(metrics_array1, metrics_array2, caption):
    """
    Table comparing percent change between two sets of binned metrics.
    """
    metrics = ['bias_conv', 'scatter_conv', 'outlier_conv', 'loss', 'mse']
    percs = []
    title = ['Metric']
    zspec_ranges = list(metrics_array1.loc[:, 'zspec_bin'].apply(lambda x: f'z: {x.left} - {x.right}'))
    heading = title + zspec_ranges
    percs.append(heading)

    for i in enumerate(metrics):
        array1_metric = np.asarray(metrics_array1.loc[:, i[1]])
        array2_metric = np.asarray(metrics_array2.loc[:, i[1]])
        perc = [calculate_percentage_change(i, j) for i, j in zip(array1_metric, array2_metric)]
        perc = [i[1] + ' percent change'] + perc
        percs.append(perc)
    print(caption, '\n')
    print(tabulate(percs, headers='firstrow', tablefmt='fancy_grid'))


def compare_point_metrics_bar(model_arr, model_names, fig_size=(10, 5), conventional_only=True, palette='colorblind'):
    """
    Bar plots comparing metrics across models.
    """
    if conventional_only:
        metrics = [model_arr[0].columns[i] for i in [2, 4, 6, 8, 9]]
    else:
        metrics = list(model_arr[0].columns[2:10])

    bar_colors = sns.color_palette(palette=palette, n_colors=len(model_arr))

    model_metrics_list = []

    for metric in metrics:
        model_metrics = []

        for i in range(0, len(model_arr)):
            model_metrics.append(model_arr[i].loc[0][metric])

        model_metrics_dict = dict(zip(model_names, model_metrics))
        model_metrics_list.append(model_metrics_dict)

    for i in range(0, len(model_metrics_list)):
        idx = list(model_metrics_list[i].keys())
        vals = np.abs(list(model_metrics_list[i].values()))
        fig = plt.figure(figsize=fig_size)
        ax = plt.bar(idx, vals, width=0.4, color=bar_colors)
        plt.xlabel(f'Model', fontsize=18)
        plt.ylabel(f'{metrics[i]}', fontsize=18)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.legend(iter(ax), model_names, fontsize=16)


# DATA SAVING

def save_with_oid_std(name, object_id, specz, photoz, photoz_err):
    """
    Saves predictions providing object id labels.
    """
    predictions = np.transpose(np.vstack((object_id, specz, photoz, photoz_err)))
    now = datetime.now()
    t_string = now.strftime('%Y_%m_%d_%H:%M:%S')
    m_string = now.strftime('%Y_%m')
    outdir = f'/predictions/{name}/{m_string}'
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    df = pd.DataFrame(predictions, columns=['object_id', 'specz', 'photoz', 'photoz_err'])
    df.to_csv(f'{outdir}/{t_string}_testing.csv', index=False)


def save_with_oid(name, object_id, specz, photoz):
    """
    Saves predictions providing object id labels, for non variational models.
    """
    photoz_err = [np.nan] * len(object_id)
    predictions = np.transpose(np.vstack((object_id, specz, photoz, photoz_err)))
    now = datetime.now()
    t_string = now.strftime('%Y_%m_%d_%H:%M:%S')
    m_string = now.strftime('%Y_%m')
    outdir = f'/predictions/{name}/{m_string}'
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    df = pd.DataFrame(predictions, columns=['object_id', 'specz', 'photoz', 'photoz_err'])
    df.to_csv(f'{outdir}/{t_string}_testing.csv', index=False)


def save_train_with_oid_std(name, object_id, specz, photoz, photoz_err):
    """
    Saves predictions on training set providing object id labels.
    """
    predictions = np.transpose(np.vstack((object_id, specz, photoz, photoz_err)))
    now = datetime.now()
    t_string = now.strftime('%Y_%m_%d_%H:%M:%S')
    m_string = now.strftime('%Y_%m')
    outdir = f'/predictions/{name}/{m_string}'
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    df = pd.DataFrame(predictions, columns=['object_id', 'specz', 'photoz', 'photoz_err'])
    df.to_csv(f'{outdir}/{t_string}_training.csv', index=False)


def save_train_with_oid(name, object_id, specz, photoz):
    """
    Saves predictions on training set providing object id labels.
    """
    photoz_err = [np.nan] * len(object_id)
    predictions = np.transpose(np.vstack((object_id, specz, photoz, photoz_err)))
    now = datetime.now()
    t_string = now.strftime('%Y_%m_%d_%H:%M:%S')
    m_string = now.strftime('%Y_%m')
    outdir = f'/predictions/{name}/{m_string}'
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    df = pd.DataFrame(predictions, columns=['object_id', 'specz', 'photoz', 'photoz_err'])
    df.to_csv(f'{outdir}/{t_string}_training.csv', index=False)


def save_validation_with_oid_std(name, object_id, specz, photoz, photoz_err):
    """
    Saves predictions on validation set providing object id labels.
    """
    predictions = np.transpose(np.vstack((object_id, specz, photoz, photoz_err)))
    now = datetime.now()
    t_string = now.strftime('%Y_%m_%d_%H:%M:%S')
    m_string = now.strftime('%Y_%m')
    outdir = f'/predictions/{name}/{m_string}'
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    df = pd.DataFrame(predictions, columns=['object_id', 'specz', 'photoz', 'photoz_err'])
    df.to_csv(f'{outdir}/{t_string}_validation.csv', index=False)


def save_validation_with_oid(name, object_id, specz, photoz):
    """
    Saves predictions on validation set providing object id labels.
    """
    photoz_err = [np.nan] * len(object_id)
    predictions = np.transpose(np.vstack((object_id, specz, photoz, photoz_err)))
    now = datetime.now()
    t_string = now.strftime('%Y_%m_%d_%H:%M:%S')
    m_string = now.strftime('%Y_%m')
    outdir = f'/predictions/{name}/{m_string}'
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    df = pd.DataFrame(predictions, columns=['object_id', 'specz', 'photoz', 'photoz_err'])
    df.to_csv(f'{outdir}/{t_string}_validation.csv', index=False)

# LSST-style evaluation metrics (reference definitions) + 2x2 grid plot

#
# These utilities are adapted from your "COMPLETE TEST-EVAL CODE (LSST requirement shading)"
# snippet. They are intentionally separate from the older HSC biweight-based
# metric utilities above, because the LSST reference definitions use:
#   Δz = (zphoto - zspec)/(1+zspec)
#   outlier fraction = mean(|Δz| > 0.15)
#   bias = mean(Δz)
#   rms  = sqrt(mean(Δz^2))
#   scatter = median(|Δz - median(Δz)|)
#   3σ outlier fraction = mean(|Δz - median(Δz)| > 3*scatter)


def photoz_metrics(zspec, zphoto, gamma=0.15):
    """
    Compute global photo-z metrics using the *reference definitions* in your snippet.

    Definitions
    -----------
    Δz = (zphoto - zspec) / (1 + zspec)

    Returns
    -------
    dict with keys:
      N, dz, median_dz, outlier_frac, catastrophic_frac, rms, bias,
      scatter, loss, three_sigma_outlier_frac
    """
    zspec = np.asarray(zspec).reshape(-1)
    zphoto = np.asarray(zphoto).reshape(-1)

    dz = (zphoto - zspec) / (1.0 + zspec)

    outlier_frac = np.mean(np.abs(dz) > 0.15)
    catastrophic_frac = np.mean(np.abs(zphoto - zspec) > 1.0)
    rms = np.sqrt(np.mean(dz ** 2))
    bias = np.mean(dz)

    med_dz = np.median(dz)
    scatter = np.median(np.abs(dz - med_dz))

    L = 1.0 - 1.0 / (1.0 + (dz / gamma) ** 2)
    loss = np.mean(L)

    three_sigma_outlier = (
        np.mean(np.abs(dz - med_dz) > 3.0 * scatter) if scatter > 0 else np.nan
    )

    return {
        "N": int(len(dz)),
        "dz": dz,
        "median_dz": float(med_dz),
        "outlier_frac": float(outlier_frac),
        "catastrophic_frac": float(catastrophic_frac),
        "rms": float(rms),
        "bias": float(bias),
        "scatter": float(scatter),
        "loss": float(loss),
        "three_sigma_outlier_frac": float(three_sigma_outlier) if np.isfinite(three_sigma_outlier) else np.nan,
    }


def binned_metrics(zspec, zphoto, n_bins=20, gamma=0.15, min_count=20, zmin=None, zmax=None):
    """
    Compute per-zspec-bin metrics using the same *reference* definitions as `photoz_metrics()`.

    Per bin (if count >= min_count):
      - outlier fraction (|Δz| > 0.15)
      - bias (mean Δz)
      - rms (sqrt(mean(Δz^2)))
      - 3σ outlier fraction

    Binning
    -------
    If zmin/zmax are provided, bins are uniform over [zmin, zmax].
    Otherwise, bins are uniform over [min(zspec), max(zspec)].

    Returns
    -------
    dict with keys:
      bins, centers, counts, outlier, bias, rms, three_sigma
    """
    zspec = np.asarray(zspec).reshape(-1)
    zphoto = np.asarray(zphoto).reshape(-1)

    if zmin is None:
        zmin = float(np.nanmin(zspec))
    if zmax is None:
        zmax = float(np.nanmax(zspec))

    bins = np.linspace(float(zmin), float(zmax), int(n_bins) + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])

    outlier = np.full(int(n_bins), np.nan, dtype=np.float64)
    bias = np.full(int(n_bins), np.nan, dtype=np.float64)
    rms = np.full(int(n_bins), np.nan, dtype=np.float64)
    three_sigma = np.full(int(n_bins), np.nan, dtype=np.float64)
    counts = np.zeros(int(n_bins), dtype=np.int64)

    for i in range(int(n_bins)):
        lo, hi = bins[i], bins[i + 1]
        m = (zspec >= lo) & (zspec < hi) if i < int(n_bins) - 1 else (zspec >= lo) & (zspec <= hi)
        counts[i] = int(m.sum())

        if counts[i] >= int(min_count):
            met = photoz_metrics(zspec[m], zphoto[m], gamma=gamma)
            outlier[i] = met["outlier_frac"]
            bias[i] = met["bias"]
            rms[i] = met["rms"]
            three_sigma[i] = met["three_sigma_outlier_frac"]

    return {
        "bins": bins,
        "centers": centers,
        "counts": counts,
        "outlier": outlier,
        "bias": bias,
        "rms": rms,
        "three_sigma": three_sigma,
    }


def _shade_below(ax, y_max, label="LSST requirement"):
    """Internal helper: shade region [0, y_max] and draw threshold line."""
    ax.axhline(y_max, linestyle="--", linewidth=1)
    ax.axhspan(0.0, y_max, alpha=0.12)
    ax.text(0.03, 0.12, label, transform=ax.transAxes)


def _shade_abs(ax, y_abs_max, label="LSST requirement"):
    """Internal helper: shade region [-y_abs_max, +y_abs_max] and draw threshold lines."""
    ax.axhline(+y_abs_max, linestyle="--", linewidth=1)
    ax.axhline(-y_abs_max, linestyle="--", linewidth=1)
    ax.axhspan(-y_abs_max, +y_abs_max, alpha=0.12)
    ax.text(0.03, 0.12, label, transform=ax.transAxes)


def plot_metrics_grid_2x2_lsst(
    zspec,
    zphoto,
    save_path=None,
    title=None,
    # LSST thresholds (defaults match your snippet)
    # lsst_outlier_max=0.10,
    lsst_bias_abs_max=0.003,
    lsst_rms_max=0.20,
    lsst_3sig_outlier_max=0.10,
    # plotting range (your snippet: 0..2.5)
    zplot_min=0.0,
    zplot_max=2.5,
    n_bins=20,
    min_count=20,
    gamma=0.15,
    show=False,
):
    """
    Create the 2x2 binned-metrics grid with LSST requirement shading.

    This mirrors your evaluation snippet:

      Panel (0,0): outlier fraction vs zspec-bin center
      Panel (0,1): bias vs zspec-bin center (shaded |bias| <= threshold)
      Panel (1,0): RMS vs zspec-bin center
      Panel (1,1): 3σ outlier fraction vs zspec-bin center

    Metrics use the reference definitions:
      Δz = (zphoto - zspec)/(1+zspec)

    Parameters
    ----------
    zspec, zphoto : array-like
        True and predicted redshifts.
    save_path : str or None
        If provided, saves the figure (PNG/PDF/etc. depends on extension).
    title : str or None
        Optional figure-level title.
    lsst_* : float
        Thresholds used for shading and dashed lines.
    zplot_min, zplot_max : float
        Only galaxies with zspec in [zplot_min, zplot_max] are used for *binning*.
        Axes are forced to this range.
    n_bins, min_count : int
        Binning config (uniform bins in zspec over [zplot_min, zplot_max]).
    gamma : float
        Gamma used in the "loss" metric inside `photoz_metrics` (not plotted here,
        but kept for consistency with the reference definitions).
    show : bool
        If True, calls plt.show(). (Recommended False for batch jobs.)

    Returns
    -------
    (fig, axs, binres)
        fig/axs: matplotlib figure/axes
        binres: dict returned by `binned_metrics`
    """
    zspec = np.asarray(zspec).reshape(-1)
    zphoto = np.asarray(zphoto).reshape(-1)

    mask_plot = (zspec >= float(zplot_min)) & (zspec <= float(zplot_max))
    zspec_plot = zspec[mask_plot]
    zphoto_plot = zphoto[mask_plot]

    binres = binned_metrics(
        zspec_plot,
        zphoto_plot,
        n_bins=int(n_bins),
        gamma=float(gamma),
        min_count=int(min_count),
        zmin=float(zplot_min),
        zmax=float(zplot_max),
    )

    centers = binres["centers"]
    ok = ~np.isnan(binres["outlier"])

    fig, axs = plt.subplots(2, 2, figsize=(12, 9), sharex=True)

    # Outlier fraction
    axs[0, 0].plot(centers[ok], binres["outlier"][ok], marker="o")
    #_shade_below(axs[0, 0], float(lsst_outlier_max))
    axs[0, 0].set_ylabel("Outlier fraction\n(|Δz| > 0.15)", fontsize=11, weight="bold")
    axs[0, 0].set_title("Outlier Fraction", fontsize=12, weight="bold")
    axs[0, 0].grid(alpha=0.2)

    # Bias
    axs[0, 1].plot(centers[ok], binres["bias"][ok], marker="o")
    _shade_abs(axs[0, 1], float(lsst_bias_abs_max))
    axs[0, 1].set_ylabel("Bias\n(mean Δz)", fontsize=11, weight="bold")
    axs[0, 1].set_title("Bias", fontsize=12, weight="bold")
    axs[0, 1].grid(alpha=0.2)

    # RMS
    axs[1, 0].plot(centers[ok], binres["rms"][ok], marker="o")
    _shade_below(axs[1, 0], float(lsst_rms_max), label="LSST requirement")
    axs[1, 0].set_xlabel("Redshift bin (zspec)", fontsize=12, weight="bold")
    axs[1, 0].set_ylabel("RMS\n(sqrt(mean(Δz²)))", fontsize=11, weight="bold")
    axs[1, 0].set_title("RMS", fontsize=12, weight="bold")
    axs[1, 0].grid(alpha=0.2)

    # 3σ outlier fraction
    axs[1, 1].plot(centers[ok], binres["three_sigma"][ok], marker="o")
    _shade_below(axs[1, 1], float(lsst_3sig_outlier_max), label="LSST requirement")
    axs[1, 1].set_xlabel("Redshift bin (zspec)", fontsize=12, weight="bold")
    axs[1, 1].set_ylabel("3σ Outlier fraction", fontsize=11, weight="bold")
    axs[1, 1].set_title("3σ Outlier Fraction", fontsize=12, weight="bold")
    axs[1, 1].grid(alpha=0.2)

    for ax in axs.ravel():
        ax.set_xlim(float(zplot_min), float(zplot_max))

    if title:
        fig.suptitle(title, fontsize=13, weight="bold")

    plt.tight_layout()

    if save_path is not None:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    return fig, axs, binres


def print_binned_metrics_table(binres, zlabel="center"):
    """
    Convenience printer for the binned metrics table (like your snippet).

    Parameters
    ----------
    binres : dict
        Output of `binned_metrics()` or from `plot_metrics_grid_2x2_lsst(...)[2]`.
    """
    centers = binres["centers"]
    counts = binres["counts"]
    outlier = binres["outlier"]
    bias = binres["bias"]
    rms = binres["rms"]
    three_sigma = binres["three_sigma"]

    print(f"{zlabel:>6}   count   outlier(|Δz|>0.15)   bias(meanΔz)      rms(Δz)      3σ_outlier")
    for c, n, o, b, r, t in zip(centers, counts, outlier, bias, rms, three_sigma):
        if np.isnan(o):
            continue
        print(f"{c:6.3f}   {int(n):5d}       {o:8.4f}         {b:+.3e}     {r:8.4f}      {t:8.4f}")

