import numpy as np
import random
import mne
import scipy.io
import matplotlib.pyplot as plt
import copy
import pickle
import os
import glob
import pandas as pd
import seaborn as sns
from numpy import linalg as LA
from scipy import signal
from scipy.linalg import toeplitz, eig, eigh, sqrtm, lstsq
from scipy.sparse.linalg import eigs
from scipy.stats import zscore, pearsonr, binomtest, binom
from sklearn.covariance import LedoitWolf
from collections import Counter
from sklearn.cluster import DBSCAN


def eig_sorted(X, option='descending'):
    '''
    Eigenvalue decomposition, with ranked eigenvalues
    X = V @ np.diag(lam) @ LA.inv(V)
    Could be replaced by eig in scipy.linalg
    '''
    lam, V = LA.eig(X)
    # lam = np.real(lam)
    # V = np.real(V)
    if option == 'descending':
        idx = np.argsort(-lam)
    elif option =='ascending':
        idx = np.argsort(lam)
    else:
        idx = range(len(lam))
        print('Warning: Not sorted')
    lam = lam[idx] # rank eigenvalues
    V = V[:, idx] # rearrange eigenvectors accordingly
    return lam, V


def geig_sorted(A, B, n_comp, option='descending'):
    '''
    Solve the generalized eigenvalue problem A V = B V diag(lam)
    Assume that A and B are real symmetric matrices
    Return the first n_comp eigenvalues and eigenvectors
    '''
    lam, V = eig(A, B) 
    lam = np.real(lam)
    V = np.real(V)
    if option == 'descending':
        idx = np.argsort(-lam)
    elif option =='ascending':
        idx = np.argsort(lam)
    else:
        idx = range(len(lam))
        print('Warning: Not sorted')
    lam = lam[idx] # rank eigenvalues
    V = V[:, idx] # rearrange eigenvectors accordingly
    return lam[:n_comp], V[:,:n_comp]


def PCAreg_inv(X, rank):
    '''
    PCA Regularized inverse of a symmetric square matrix X
    rank could be a smaller number than rank(X)
    '''
    lam, V = eig_sorted(X)
    lam = lam[:rank]
    V = V[:, :rank]
    inv = V @ np.diag(1/lam) @ np.transpose(V)
    return inv


def schmidt_orthogonalization(vectors):
    vector_dim, num_vectors = vectors.shape
    orthogonal_vectors = np.zeros((vector_dim, num_vectors))
    for i in range(num_vectors):
        orthogonal_vector = vectors[:, i]
        for j in range(i):
            orthogonal_vector -= np.dot(vectors[:, i], orthogonal_vectors[:, j]) / np.dot(orthogonal_vectors[:, j], orthogonal_vectors[:, j]) * orthogonal_vectors[:, j]
        orthogonal_vectors[:, i] = orthogonal_vector / np.linalg.norm(orthogonal_vector)
    return orthogonal_vectors


def expand_data_to_3D(data):
    '''
    Expand 1D or 2D data to 3D data
    '''
    if np.ndim(data) == 1:
        data = np.expand_dims(np.expand_dims(data, axis=1), axis=2)
    elif np.ndim(data) == 2:
        data = np.expand_dims(data, axis=2)
    return data


def regress_out(X, Y):
    '''
    Regress out Y from X
    X: T x Dx or T x Dx x N
    Y: T x Dy or T,
    '''
    if np.ndim(Y) == 1:
        Y = np.expand_dims(Y, axis=1)
    if np.ndim(X) == 3:
        if np.ndim(Y) == 2:
            X_res = copy.deepcopy(X)
            for i in range(X.shape[2]):
                W = lstsq(Y, X[:,:,i])[0]
                X_res[:,:,i] = X[:,:,i] - Y @ W
        elif np.ndim(Y) == 3:
            X_res = copy.deepcopy(X)
            for i in range(X.shape[2]):
                W = lstsq(Y[:,:,i], X[:,:,i])[0]
                X_res[:,:,i] = X[:,:,i] - Y[:,:,i] @ W
        else:
            raise ValueError('Check the dimension of Y')
    elif np.ndim(X) == 2:
        assert np.ndim(Y) == 2, 'Check the dimension of Y'
        W = lstsq(Y, X)[0]
        X_res = X - Y @ W
    else:
        raise ValueError('Check the dimension of X')
    return X_res


def regress_out_2D_pair(X, Y, C):
    '''
    Regress out C from both X and Y
    '''
    if np.ndim(X) == 1:
        X = np.expand_dims(X, axis=1)
    if np.ndim(Y) == 1:
        Y = np.expand_dims(Y, axis=1)
    X_res = regress_out(X, C)
    Y_res = regress_out(Y, C)
    return X_res, Y_res


def regress_out_2D_pair_trials(X_trials, Y_trials, C_trials):
    '''
    Regress out C from both X and Y
    '''
    X_res_trials = []
    Y_res_trials = []
    for X, Y, C in zip(X_trials, Y_trials, C_trials):
        X_res, Y_res = regress_out_2D_pair(X, Y, C)
        X_res_trials.append(X_res)
        Y_res_trials.append(Y_res)
    return X_res_trials, Y_res_trials


def further_regress_out(data_3D, confound_3D, L_d, L_c, offset_d, offset_c):
    N = data_3D.shape[2]
    data_clean_list = []
    for n in range(N):
        data = block_Hankel(data_3D[:,:,n], L_d, offset_d)
        confound = block_Hankel(confound_3D[:,:,n], L_c, offset_c)
        data_clean = regress_out(data, confound)
        data_clean_list.append(data_clean)
    data_clean_3D = np.stack(data_clean_list, axis=2)
    return data_clean_3D


def further_regress_out_list(X_list, confound_list, L_d, L_c, offset_d, offset_c):
    X_list = [expand_data_to_3D(X) for X in X_list]
    confound_list = [expand_data_to_3D(confound) for confound in confound_list]
    N = max(X_list[0].shape[2], confound_list[0].shape[2])
    X_list = [np.tile(X,(1,1,N)) if X.shape[2] == 1 else X for X in X_list]
    confound_list = [np.tile(confound,(1,1,N)) if confound.shape[2] == 1 else confound for confound in confound_list]
    # Do regression on the entire concatenated data
    # len_list = [X.shape[0] for X in X_list]
    # X_reg = further_regress_out(np.concatenate(tuple(X_list), axis=0), np.concatenate(tuple(confound_list), axis=0), L_d, L_c, offset_d, offset_c)
    # X_reg_list = np.split(X_reg, np.cumsum(len_list)[:-1], axis=0)
    # Do regression per video
    X_reg_list = [further_regress_out(X, confound, L_d, L_c, offset_d, offset_c) for X, confound in zip(X_list, confound_list)]
    return X_reg_list


def regress_out_confounds(data_list, feat_att_list, feat_unatt_list, confound_list, L_data, L_Stim, offset_data, offset_Stim):
    '''
    Regressing confound (modality to be controlled) out of the data and features
    '''
    data_reg = further_regress_out_list(data_list, confound_list, L_data, L_data, offset_data, offset_data)
    feat_att_reg = further_regress_out_list(feat_att_list, confound_list, L_Stim, L_data, offset_Stim, offset_data)
    feat_unatt_reg = further_regress_out_list(feat_unatt_list, confound_list, L_Stim, L_data, offset_Stim, offset_data)
    return (data_reg, feat_att_reg, feat_unatt_reg)


def stack_modal(modal_nested_list):
    nb_video = len(modal_nested_list[0])
    dim_list = [modal[0].shape[1] for modal in modal_nested_list]
    stacked_list = []
    for i in range(nb_video):
        modal_list = [modal[i] for modal in modal_nested_list]
        modal_stacked = np.concatenate(tuple(modal_list), axis=1)
        stacked_list.append(modal_stacked)
    return stacked_list, dim_list


def get_cov_mtx(X, dim_list, regularization=None):
    '''
    Get the covariance matrix of X (T x dimX) with or without regularization
    dim_ilst is a list of dimensions of each modality (data from different subjects can also be viewed as different modalities)
    sum(dim_list) = dimX
    '''
    Rxx = np.cov(X, rowvar=False)
    Dxx = np.zeros_like(Rxx)
    dim_accumu = 0
    for dim in dim_list:
        if regularization == 'lwcov':
            Rxx[dim_accumu:dim_accumu+dim, dim_accumu:dim_accumu+dim] = LedoitWolf().fit(X[:, dim_accumu:dim_accumu+dim]).covariance_
        Dxx[dim_accumu:dim_accumu+dim, dim_accumu:dim_accumu+dim] = Rxx[dim_accumu:dim_accumu+dim, dim_accumu:dim_accumu+dim]
        dim_accumu += dim
    return Rxx, Dxx


def bandpass(data, fs, band):
    '''
    Bandpass filter
    Inputs:
        data: T x D
        fs: sampling frequency
        band: frequency band
    Outputs:
        filtered data: T x D        
    '''
    b, a = scipy.signal.butter(5, np.array(band), btype='bandpass', fs=fs)
    filtered = scipy.signal.filtfilt(b, a, data, axis=0)
    return filtered


def extract_freq_band(eeg, fs, band, normalize=False):
    '''
    Extract frequency band from EEG data
    Inputs:
        eeg: EEG data
        fs: sampling frequency
        band: frequency band
        normalize: whether to normalize the bandpassed data
    Outputs:
        eeg_band: bandpassed EEG data
    '''
    if eeg.ndim < 3:
        eeg_band = bandpass(eeg, fs, band)
        eeg_band = eeg_band / np.linalg.norm(eeg_band, 'fro') if normalize else eeg_band
    else:
        N = eeg.shape[2]
        eeg_band =np.zeros_like(eeg)
        for n in range(N):
            eeg_band[:,:,n] = bandpass(eeg[:,:,n], fs, band)
            eeg_band[:,:,n] = eeg_band[:,:,n] / np.linalg.norm(eeg_band[:,:,n], 'fro') if normalize else eeg_band[:,:,n]
    return eeg_band


def Hankel_mtx(L_timefilter, x, offset=0):
    '''
    Calculate the Hankel matrix
    Convolution: y(t)=x(t)*h(t)
    In matrix form: y=Xh E.g. time lag = 3
    If offset=0,
    h = h(0); h(1); h(2)
    X = 
    x(0)   x(-1)  x(-2)
    x(1)   x(0)   x(-1)
            ...
    x(T-1) x(T-2) x(T-3)
    If offset !=0, e.g., offset=1,
    h = h(-1); h(0); h(1)
    X = 
    x(1)   x(0)   x(-1)
    x(2)   x(1)   x(0)
            ...
    x(T)   x(T-1) x(T-2)
    Unknown values are set as 0
    This is useful when we want to remove segments (e.g., blinks, saccades) in the signals.
    '''
    first_col = np.zeros(L_timefilter)
    first_col[0] = x[0]
    if offset != 0:
        x = np.append(x, [np.zeros((1,offset))])
    hankel_mtx = np.transpose(toeplitz(first_col, x))
    if offset != 0:
        hankel_mtx = hankel_mtx[offset:,:]
    return hankel_mtx


def block_Hankel(X, L, offset=0):
    '''
    For spatial-temporal filter, calculate the block Hankel matrix
    Inputs:
    X: T(#sample)xD(#channel)
    L: number of time lags; 
    offset: offset of time lags; from -(L-1) to 0 (offset=0) or offset-(L-1) to offset
    '''
    if np.ndim(X) == 1:
        X = np.expand_dims(X, axis=1)
    Hankel_list = [Hankel_mtx(L, X[:,i], offset) for i in range(X.shape[1])]
    blockHankel = np.concatenate(tuple(Hankel_list), axis=1)
    return blockHankel


def hankelize_data_multisub(data_multisub, L, offset):
    N = data_multisub.shape[2]
    X_list = [block_Hankel(data_multisub[:,:,n], L, offset) for n in range(N)]
    X = np.stack(X_list, axis=2)
    return X


def random_combination(iterable, r):
    "Random selection from itertools.combinations(iterable, r)"
    pool = tuple(iterable)
    n = len(pool)
    indices = sorted(random.sample(range(n), r))
    return [pool[i] for i in indices]


def transformed_GEVD(Dxx, Rxx, rho, dimStim, n_components):
    Rxx_hat = copy.deepcopy(Rxx)
    Rxx_hat[:, -dimStim:] = np.sqrt(rho) * Rxx_hat[:, -dimStim:]
    Rxx_hat[-dimStim:, :] = np.sqrt(rho) * Rxx_hat[-dimStim:, :]
    Rxx_hat = (Rxx_hat + Rxx_hat.T)/2
    lam, W = eigh(Dxx, Rxx_hat, subset_by_index=[0,n_components-1]) # automatically ascend
    W[-dimStim:, :] = np.sqrt(1/rho) * W[-dimStim:, :]
    # Alternatively:
    # Rxx_hat = copy.deepcopy(Rxx)
    # Rxx_hat[:,-D_stim*L_Stim:] = Rxx_hat[:,-D_stim*L_Stim:]*rho
    # Rxx_hat[-D_stim*L_Stim:,:] = Rxx_hat[-D_stim*L_Stim:,:]*rho
    # Dxx_hat = copy.deepcopy(Dxx)
    # Dxx_hat[:,-D_stim*L_Stim:] = Dxx_hat[:,-D_stim*L_Stim:]*rho
    # lam, W = eigh(Dxx_hat, Rxx_hat, subset_by_index=[0,self.n_components-1])
    return lam, W


def into_trials(data, fs, t=60, start_points=None):
    if np.ndim(data)==1:
        data = np.expand_dims(data, axis=1)
    T = data.shape[0]
    if start_points is not None:
        # has a target number of trials with specified start points, then randomly select nb_trials trials
        # select data from start_points along axis 0
        data_trials = [data[start:start+fs*t, ...] for start in start_points]
    else:
        # does not have a target number of trials, then divide data into t s trials without overlap
        # if T is not a multiple of t sec, then discard the last few samples
        T_trunc = T - T%(fs*t)
        data_intmin = data[:T_trunc, ...]
        # segment X_intmin into 1 min trials along axis 0
        data_trials = np.split(data_intmin, int(T/(fs*t)), axis=0)
    return data_trials


def select_distractors(data_list, fs, t, start_point):
    assert all(data.shape[0] == data_list[0].shape[0] for data in data_list)
    data_list = [np.expand_dims(data, axis=1) if np.ndim(data)==1 else data for data in data_list]
    adjacent_start = max(start_point - fs, 0)
    adjacent_end = min(start_point + (t+1)*fs, data_list[0].shape[0])
    # remove the target trial from the data
    data_distractor_list = [np.delete(data, range(adjacent_start, adjacent_end), axis=0) for data in data_list]
    # randomly select one trial from the rest of the data
    start_points_distractor = np.random.randint(0, len(data_distractor_list[0])-t*fs, size=1)[0]
    seg_distractor_list = [data_distractor[start_points_distractor:start_points_distractor+t*fs, ...] for data_distractor in data_distractor_list]
    return seg_distractor_list


def shift_trials(data_trials, shift=None):
    '''
    Given a list of trials, move part of the trials to the end of the list
    '''
    nb_trials = len(data_trials)
    if shift is None:
        shift = nb_trials//3
    trials_shifted = [data_trials[(n+shift)%nb_trials] for n in range(nb_trials)]
    return trials_shifted


def select_mismatches(data_trials, nb_mismatch):
    '''
    Given a list of trials, select nb_mismatch mismatched trials for each trial
    '''
    nb_trials = len(data_trials)
    match_indices_list = []
    mismatch_indices_list = []
    for i in range(nb_trials):
        possible_indices = [j for j in range(nb_trials) if j != i]
        if nb_mismatch > len(possible_indices):
            nb_mismatch = len(possible_indices)
        mismatch_indices = random.sample(possible_indices, nb_mismatch)
        match_indices = [i]*nb_mismatch
        mismatch_indices_list.extend(mismatch_indices)
        match_indices_list.extend(match_indices)
    return mismatch_indices_list, match_indices_list


def match_mismatch_pairs(X_trials, Y_trials, nb_mismatch):
    mismatch_indices_list, match_indices_list = select_mismatches(Y_trials, nb_mismatch)
    matches_X = [X_trials[i] for i in match_indices_list]
    matches_Y = [Y_trials[i] for i in match_indices_list]
    mismatches_Y = [Y_trials[i] for i in mismatch_indices_list]
    return matches_X, matches_Y, mismatches_Y


def split_multi_mod_LVO(nested_datalist, leave_out=2):
    '''
    Datasets are organized in nested datalist: [[EEG_1, EEG_2, ... ], [Vis_1, Vis_2, ... ], [Sd_1, Sd_2, ... ]]
    Create training and test lists for leave-one-video-out cross-validation
    - A training list: [[EEG_train, Vis_train, Sd_train]_1, [EEG_train, Vis_train, Sd_train]_2, ...]
    - A test list: [[EEG_test, Vis_test, Sd_test]_1, [EEG_test, Vis_test, Sd_test]_2, ...]
    '''
    nb_videos = len(nested_datalist[0])
    train_list_folds = []
    test_list_folds = []
    for i in range(0, nb_videos, leave_out):
        indices_train = [j for j in range(nb_videos) if j not in range(i, i+leave_out)]
        indices_test = [j for j in range(i, i+leave_out)]
        train_list_folds.append([np.concatenate(tuple([mod[i] for i in indices_train]), axis=0) if mod is not None else None for mod in nested_datalist])
        test_list_folds.append([np.concatenate(tuple([mod[i] for i in indices_test]), axis=0) if mod is not None else None for mod in nested_datalist])
    return train_list_folds, test_list_folds


def sig_level_binomial_test(p_value, total_trials, p=0.5):
    critical_value = binom.ppf(1-p_value, total_trials, p=p)
    critical_value = critical_value+1 if (1 - binom.cdf(critical_value, total_trials, p=p) > p_value) else critical_value # in case ppf returns a value that leads to a closer but larger p-value
    sig_level = int(critical_value+1)/total_trials
    return sig_level


def eval_mm(corr_match_fold, corr_mismatch_fold, nb_comp_into_account=2, message=True):
    # Remove rows where any value is NaN (because the trial length is too long for some folds/subjects)
    idx_not_nan = ~np.isnan(corr_match_fold).any(axis=1)
    corr_match_fold = corr_match_fold[idx_not_nan,:]
    corr_mismatch_fold = corr_mismatch_fold[idx_not_nan,:]
    corr_match_cv = np.mean(corr_match_fold, axis=0)
    corr_mismatch_cv = np.mean(corr_mismatch_fold, axis=0)
    corr_match_fold = np.array([np.sort(row)[::-1] for row in corr_match_fold])
    corr_mismatch_fold = np.array([np.sort(row)[::-1] for row in corr_mismatch_fold])
    nb_correct = sum(corr_match_fold[:,:nb_comp_into_account].sum(axis=1)>corr_mismatch_fold[:,:nb_comp_into_account].sum(axis=1))
    nb_test = corr_match_fold.shape[0]
    acc = nb_correct/nb_test
    p_value = binomtest(nb_correct, nb_test, alternative='greater').pvalue
    acc_sig = sig_level_binomial_test(0.05, nb_test)
    if message:
        print('Mean corr with match features across trials and folds: ', corr_match_cv)
        print('Mean corr with mismatch features across trials and folds: ', corr_mismatch_cv)
        print('Accuracy: ', acc, ' p-value: ', p_value, 'Number of tests: ', nb_test)
    return acc, p_value, acc_sig


def eval_mm_CC12(corr_match_fold, corr_mismatch_fold, nb_comp_into_account=2, message=True):
    # Remove rows where any value is NaN (because the trial length is too long for some folds/subjects)
    idx_not_nan = ~np.isnan(corr_match_fold).any(axis=1)
    corr_match_fold = corr_match_fold[idx_not_nan,:]
    corr_mismatch_fold = corr_mismatch_fold[idx_not_nan,:]
    corr_match_cv = np.mean(corr_match_fold, axis=0)
    corr_mismatch_cv = np.mean(corr_mismatch_fold, axis=0)
    nb_correct = sum(corr_match_fold[:, :2].sum(axis=1) > corr_mismatch_fold[:, :2].sum(axis=1))
    nb_test = corr_match_fold.shape[0]
    # print(nb_test)
    acc = nb_correct/nb_test
    p_value = binomtest(nb_correct, nb_test, alternative='greater').pvalue
    acc_sig = sig_level_binomial_test(0.05, nb_test)
    if message:
        print('Mean corr with match features across trials and folds: ', corr_match_cv)
        print('Mean corr with mismatch features across trials and folds: ', corr_mismatch_cv)
        print('Accuracy: ', acc, ' p-value: ', p_value, 'Number of tests: ', nb_test)
    return acc, p_value, acc_sig


def eval_compete(corr_att_fold, corr_unatt_fold, TRAIN_WITH_ATT, range_into_account=3, nb_comp_into_account=2, message=True):
    # Remove rows where any value is NaN (because the trial length is too long for some folds/subjects)
    idx_not_nan = ~np.isnan(corr_att_fold).any(axis=1)
    corr_att_fold = corr_att_fold[idx_not_nan,:]
    corr_unatt_fold = corr_unatt_fold[idx_not_nan,:]
    nb_test = corr_att_fold.shape[0]
    corr_att_cv = np.mean(corr_att_fold, axis=0)
    corr_unatt_cv = np.mean(corr_unatt_fold, axis=0)
    corr_att_fold = np.array([np.sort(row[:range_into_account])[::-1] for row in corr_att_fold])
    corr_unatt_fold = np.array([np.sort(row[:range_into_account])[::-1] for row in corr_unatt_fold])
    nb_correct = sum(corr_att_fold[:,:nb_comp_into_account].sum(axis=1)>corr_unatt_fold[:,:nb_comp_into_account].sum(axis=1))
    if not TRAIN_WITH_ATT:
        nb_correct = nb_test - nb_correct
    acc = nb_correct/nb_test 
    p_value = binomtest(nb_correct, nb_test, alternative='greater').pvalue
    acc_sig = sig_level_binomial_test(0.05, nb_test)
    if message:
        print('Mean corr with attended features across trials and folds: ', corr_att_cv)
        print('Mean corr with unattended features across trials and folds: ', corr_unatt_cv)
        print('Accuracy: ', acc, ' p-value: ', p_value, 'Number of tests: ', nb_test)
    return acc, p_value, acc_sig, corr_att_cv, corr_unatt_cv


def eval_compete_3D(corr_att_fold, corr_unatt_fold, TRAIN_WITH_ATT, range_into_account=3, nb_comp_into_account=2, message=True):
    acc_list = []
    p_value_list = []
    acc_sig_list = []
    corr_att_cv_list = []
    corr_unatt_cv_list = []
    for i in range(corr_att_fold.shape[2]):
        acc, p_value, acc_sig, corr_att_cv, corr_unatt_cv = eval_compete(corr_att_fold[:,:,i], corr_unatt_fold[:,:,i], TRAIN_WITH_ATT, range_into_account, nb_comp_into_account, message)
        acc_list.append(acc)
        p_value_list.append(p_value)
        acc_sig_list.append(acc_sig)
        corr_att_cv_list.append(corr_att_cv)
        corr_unatt_cv_list.append(corr_unatt_cv)
    acc = np.stack(acc_list, axis=0)
    p_value = np.stack(p_value_list, axis=0)
    acc_sig = np.stack(acc_sig_list, axis=0)
    corr_att_cv = np.stack(corr_att_cv_list, axis=0)
    corr_unatt_cv = np.stack(corr_unatt_cv_list, axis=0)
    return acc, p_value, acc_sig, corr_att_cv, corr_unatt_cv


def W_organize(W, datalist, Llist):
    '''
    Input: 
    W generated by GCCA_multi_modal
    Output:
    Organized W list containing W of each modality 
    '''
    W_list = []
    dim_start = 0
    for i in range(len(datalist)):
        rawdata = datalist[i]
        L = Llist[i]
        if np.ndim(rawdata) == 3:
            _, D, N = rawdata.shape
            dim_end = dim_start + D*L*N
            W_temp = W[dim_start:dim_end,:]
            W_stack = np.reshape(W_temp, (N,D*L,-1))
            W_list.append(np.transpose(W_stack, [1,0,2]))
        elif np.ndim(rawdata) == 2:
            _, D = rawdata.shape
            dim_end = dim_start + D*L
            W_list.append(W[dim_start:dim_end,:])
        else:
            print('Warning: Check the dim of data')
        dim_start = dim_end
    return W_list


def F_organize(F_redun, L, offset, avg=True):
    '''
    Extract the forward model corresponding to the correct time points from the redundant forward model F_redun
    Input: 
    F_redun: DLxNxK or DLxK
    Output:
    Forward model DxNxK or DxK
    '''
    if np.ndim(F_redun) == 3:
        DL, _, _ = F_redun.shape
    else:
        DL, _ = F_redun.shape
    D = int(DL/L)
    indices = [i*L+offset for i in range(D)]
    if np.ndim(F_redun) == 3:
        F = F_redun[indices,:,:]
        if avg:
            F = np.average(F, axis=1)
    else:
        F = F_redun[indices,:]
    return F


def forward_model(X, W_Hankel, L=1, offset=0):
    '''
    Reference: On the interpretation of weight vectors of linear models in multivariate neuroimaging https://www.sciencedirect.com/science/article/pii/S1053811913010914
    Backward models: Extract latent factors as functions of the observed data s(t) = W^T x(t)
    Forward models: Reconstruct observations from latent factors x(t) = As(t) + n(t)
    x(t): D-dimensional observations
    s(t): K-dimensional latent factors
    W: backward model
    A: forward model

    In our use case the backward model can be found using (G)CCA. Latent factors are the representations generated by different components.
    X_Hankel W_Hankel = S     X:TxDL W:DLxK S:TxK
    S F.T = X                 F: DxK
    F = X.T X_Hankel W_Hankel inv(W_Hankel.T X_Hankel.T X_Hankel W_Hankel)

    Inputs:
    X: observations (one subject) TxD
    W_Hankel: filters/backward models DLxK
    L: time lag (if temporal-spatial)

    Output:
    F: forward model
    '''
    if L == 1:
        Rxx = np.cov(X, rowvar=False)
        F = Rxx@W_Hankel@LA.inv(W_Hankel.T@Rxx@W_Hankel)
    else:
        X_block_Hankel = block_Hankel(X, L, offset)
        F = X.T@X_block_Hankel@W_Hankel@LA.inv(W_Hankel.T@X_block_Hankel.T@X_block_Hankel@W_Hankel)
    return F


def phase_scramble_2D(data):
    # Initialize an array to hold the scrambled data
    scrambled_data = np.zeros_like(data, dtype=complex)
    T, D = data.shape
    # Generate random phase shifts for half of the spectrum
    half_T = T // 2 if T % 2 == 0 else (T + 1) // 2
    random_phase_half = np.exp(1j * np.random.uniform(0, 2*np.pi, size=half_T))
    # Ensure conjugate symmetry
    random_phase_full = np.concatenate(([1], random_phase_half[1:half_T], [1], np.conj(random_phase_half[1:half_T][::-1]))) if T%2==0 else np.concatenate(([1], random_phase_half[1:half_T], np.conj(random_phase_half[1:half_T][::-1])))
    # Loop over channels
    for i in range(D):  # Assuming data.shape = (time, channel)
        # Perform FFT on each channel independently
        fft_result = np.fft.fft(data[:, i])
        amplitude = np.abs(fft_result)
        # Apply the random phase shifts
        scrambled_fft = amplitude * random_phase_full
        scrambled_data[:, i] = np.fft.ifft(scrambled_fft)
    return scrambled_data.real


def phase_scramble_3D(data):
    _, _, N = data.shape
    scrambled_data = np.zeros_like(data)
    for n in range(N):
        scrambled_data[:,:,n] = phase_scramble_2D(data[:,:,n])
    return scrambled_data


def shuffle_block(X, block_len):
    '''
    Shuffle the blocks of X along the time axis for each subject.
    '''
    T, D, N = X.shape
    if T%block_len != 0:
        append_arr = np.zeros((block_len-T%block_len, D, N))
        X = np.concatenate((X, append_arr), axis=0)
    T_appended = X.shape[0]
    X_shuffled = np.zeros_like(X)
    for n in range(N):
        blocks = [X[i:i+block_len, :, n] for i in range(0, T_appended, block_len)]
        random.shuffle(blocks)
        X_shuffled[:,:,n] = np.concatenate(tuple(blocks), axis=0)
    return X_shuffled


def shuffle_2D(X, block_len):
    T, D = X.shape
    if T%block_len != 0:
        append_arr = np.zeros((block_len-T%block_len, D))
        X = np.concatenate((X, append_arr), axis=0)
        T, _ = X.shape
    X_block = X.reshape((T//block_len, block_len, D))
    X_shuffle_block = np.random.permutation(X_block)
    X_shuffle = X_shuffle_block.reshape((T, D))
    return X_shuffle


def shuffle_3D(X, block_len):
    '''
    Same as shuffle_block(X, block_len)
    '''
    T, D, N = X.shape
    if T%block_len != 0:
        append_arr = np.zeros((block_len-T%block_len, D, N))
        X = np.concatenate((X, append_arr), axis=0)
    X_shuffled = np.zeros_like(X)
    for n in range(N):
        X_shuffled[:,:,n] = shuffle_2D(X[:,:,n], block_len)
    return X_shuffled


def shuffle_datalist(datalist, block_len):
    '''
    Shuffle the blocks of X along the time axis for each subject.
    '''
    datalist_shuffled = []
    for data in datalist:
        if np.ndim(data) == 2:
            datalist_shuffled.append(shuffle_2D(data, block_len))
        elif np.ndim(data) == 3:
            datalist_shuffled.append(shuffle_3D(data, block_len))
    return datalist_shuffled


def EEG_normalization(data, len_seg):
    '''
    Normalize the EEG data.
    Subtract data of each channel by the mean of it
    Divide data into several segments, and for each segment, divide the data matrix by its Frobenius norm.
    Inputs:
    data: EEG data D x T
    len_seg: length of the segments
    Output:
    normalized_data
    '''
    _, T = data.shape
    n_blocks = T // len_seg + 1
    data_blocks = np.array_split(data, n_blocks, axis=1)
    data_zeromean = [db - np.mean(db, axis=1, keepdims=True) for db in data_blocks]
    normalized_blocks = [db/LA.norm(db) for db in data_zeromean]
    normalized_data = np.concatenate(tuple(normalized_blocks), axis=1)
    return normalized_data


def extract_highfreq(EEG, resamp_freqs, band=[15,20], ch_eog=None, regression=False, normalize=True):
    '''
    EEG signals -> band-pass filter -> high-frequency signals -> Hilbert transform -> signal envelope -> low-pass filter -> down-sampled envelope -> noramalized envelope
    Inputs:
    EEG: EEG signals with original sampling rate
    resamp_freqs: resampling frequency
    band: the frequency band to be kept
    Outputs:
    envelope: the envelope of high-frequency signals
    '''
    # EOG channels are marked as 'eeg' now
    # Filter both eeg and eog channels with a band-pass filter
    EEG_band = EEG.filter(l_freq=band[0], h_freq=band[1], picks=['eeg'])
    # Extract the envelope of signals
    envelope = EEG_band.copy().apply_hilbert(picks=['eeg'], envelope=True)
    # Mark EOG channels as 'eog'
    if ch_eog is not None:
        type_true = ['eog']*len(ch_eog)
        change_type_dict = dict(zip(ch_eog, type_true))
        envelope.set_channel_types(change_type_dict)
        # Regress out the filtered EOG signals before extracting the envelope of high-frequency signals
        if regression:
            EOGweights = mne.preprocessing.EOGRegression(picks='eeg', proj=False).fit(envelope)
            envelope = EOGweights.apply(envelope, copy=False)
    envelope = envelope.resample(sfreq=resamp_freqs)
    if normalize:
        eeg_channel_indices = mne.pick_types(envelope.info, eeg=True)
        eegdata, _ = envelope[eeg_channel_indices]
        envelope._data[eeg_channel_indices, :] = EEG_normalization(eegdata, resamp_freqs*60)
    return envelope


def preprocessing(file_path, HP_cutoff = 0.5, AC_freqs=50, band=None, resamp_freqs=None, bads=[], eog=True, regression=False, normalize=False):
    '''
    Preprocessing of the raw signal
    Re-reference -> Highpass filter (-> downsample)
    No artifact removal technique has been applied yet

    Inputs:
    file_path: location of the eeg dataset
    HP_cutoff: cut off frequency of the high pass filter (for removing DC components and slow drifts)
    AC_freqs: AC power line frequency
    resamp_freqs: resampling frequency (if None then resampling is not needed)
    bads: list of bad channels
    eog: if contains 4 eog channels
    regression: whether regresses eog out

    Output:
    preprocessed: preprocessed eeg
    fs: the sample frequency of the EEG signal (original or down sampled)
    '''
    #load data
    raw_lab = mne.io.read_raw_eeglab(file_path, preload=True)
    fsEEG = raw_lab.info['sfreq']

    # Rename channels and set montages
    biosemi_layout = mne.channels.read_layout('biosemi')
    ch_names_map = dict(zip(raw_lab.info['ch_names'], biosemi_layout.names))
    raw_lab.rename_channels(ch_names_map)
    montage = mne.channels.make_standard_montage('biosemi64')
    raw_lab.set_montage(montage)
    

    #interpolate the bads
    raw_lab.info['bads'] = bads
    if len(bads)>0:
        # Interpolate bad channels
        raw_lab.interpolate_bads()

    # Re-reference
    # raw_lab.set_eeg_reference(ref_channels=['Cz']) # Select the reference channel to be Cz
    raw_lab.set_eeg_reference(ref_channels='average')
    # If there are EOG channels, first treat them as EEG channels and do re-referencing, filtering and resampling.
    if eog:
        misc_names = [raw_lab.info.ch_names[i] for i in mne.pick_types(raw_lab.info, misc=True)]
        # eog_data, _ = raw_lab[misc_names]
        # eog_channel_indices = mne.pick_channels(raw_lab.info['ch_names'], include=misc_names)
        type_eeg = ['eeg']*len(misc_names)
        change_type_dict = dict(zip(misc_names, type_eeg))
        raw_lab.set_channel_types(change_type_dict)
        # Take the average of four EOG channels as the reference
        # raw_lab._data[eog_channel_indices, :] = eog_data - np.average(eog_data, axis=0)
    else:
        misc_names = None


    # Highpass filter - remove DC components and slow drifts
    raw_highpass = raw_lab.copy().filter(l_freq=HP_cutoff, h_freq=None)
    # raw_highpass.compute_psd().plot(average=True)


    # Remove power line noise
    raw_notch = raw_highpass.copy().notch_filter(freqs=AC_freqs)
    # raw_notch.compute_psd().plot(average=True)

    # Resampling:
    # Anti-aliasing has been implemented in mne.io.Raw.resample before decimation
    # https://mne.tools/stable/generated/mne.io.Raw.html#mne.io.Raw.resample
    if resamp_freqs is not None:
        if band is not None:
            highfreq = extract_highfreq(raw_notch.copy(), resamp_freqs, band, misc_names, regression, normalize)
        else:
            highfreq = None
        raw_downsampled = raw_notch.copy().resample(sfreq=resamp_freqs)
        # raw_downsampled.compute_psd().plot(average=True)
        preprocessed = raw_downsampled
        fs = resamp_freqs
    else:
        highfreq = None
        preprocessed = raw_notch
        fs = fsEEG
        
    # Then set EOG channels to their true type
    if eog:
        type_true = ['eog']*len(misc_names)
        change_type_dict = dict(zip(misc_names, type_true))
        preprocessed.set_channel_types(change_type_dict)

    if regression:
        EOGweights = mne.preprocessing.EOGRegression(picks='eeg', proj=False).fit(preprocessed)
        preprocessed = EOGweights.apply(preprocessed, copy=False)

    if normalize:
        eeg_channel_indices = mne.pick_types(preprocessed.info, eeg=True)
        eegdata, _ = preprocessed[eeg_channel_indices]
        preprocessed._data[eeg_channel_indices, :] = EEG_normalization(eegdata, fs*60)

    return preprocessed, fs, highfreq


def clean_features(feats, smooth=True):
    y = copy.deepcopy(feats)
    T, nb_feature = y.shape
    for i in range(nb_feature):
        # interpolate NaN values (linearly)
        nans, x= np.isnan(y[:,i]), lambda z: z.nonzero()[0]
        if any(nans):
            f1 = scipy.interpolate.interp1d(x(~nans), y[:,i][~nans], fill_value='extrapolate')
            y[:,i][nans] = f1(x(nans))
        if smooth:
            # extract envelope by finding peaks and interpolating peaks with spline
            idx_peaks = scipy.signal.find_peaks(y[:,i])[0]
            idx_rest = np.setdiff1d(np.array(range(T)), idx_peaks)
            # consider use quadratic instead
            f2 = scipy.interpolate.interp1d(idx_peaks, y[:,i][idx_peaks], kind='cubic', fill_value='extrapolate')
            y[:,i][idx_rest] = f2(idx_rest)
    return y


def plot_spatial_resp(forward_model, corr_components, file_name, fig_size=(10, 4)):
    _, n_components = forward_model.shape
    biosemi_layout = mne.channels.read_layout('biosemi')
    create_info = mne.create_info(biosemi_layout.names, ch_types='eeg', sfreq=30)
    create_info.set_montage('biosemi64')
    # vmax = np.max(np.abs(forward_model))
    # vmin = np.min(np.abs(forward_model))
    if n_components < 5:
        n_row = 1
        n_column = n_components
    else:
        if n_components % 5 != 0:
            n_row = n_components//5 + 1
        else:
            n_row = n_components//5
        n_column = 5
    fig, axes = plt.subplots(nrows=n_row, ncols=n_column, figsize=fig_size)
    fig.tight_layout()
    fig.subplots_adjust(right=0.8)
    comp = 0
    for ax in axes.flat:
        if comp < n_components:
            im, _ = mne.viz.plot_topomap(np.abs(forward_model[:,comp]), create_info, ch_type='eeg', axes=ax, show=False)#, vlim=(vmin, vmax))
            ax.set_title("CC: {order}\n corr: {corr:.3f}".format(order=comp+1, corr=corr_components[comp]))
        else:
            ax.axis('off')
        comp += 1
    cbar_ax = fig.add_axes([0.85, 0.3, 0.02, 0.5])
    fig.colorbar(im, cax=cbar_ax, label='Weight')
    plt.savefig(file_name, dpi=600)
    plt.close()


def plot_accuracy_percentage(corr_att, corr_unatt, sim, figure_dir, Subj_ID, nb_comp_into_account=2, name_prepend='Test_'):
    # Remove rows where any value is NaN (because the trial length is too long for some folds/subjects)
    idx_not_nan = ~np.isnan(corr_att).any(axis=1)
    corr_att = corr_att[idx_not_nan,:]
    corr_unatt = corr_unatt[idx_not_nan,:]
    corr_att = np.array([np.sort(row)[::-1] for row in corr_att])
    corr_unatt = np.array([np.sort(row)[::-1] for row in corr_unatt])
    stat_att = np.sum(corr_att[:,:nb_comp_into_account], axis=1)
    stat_unatt = np.sum(corr_unatt[:,:nb_comp_into_account], axis=1)
    label = stat_att > stat_unatt
    rank_sim = np.argsort(sim)
    label = label[rank_sim]
    sim = sim[rank_sim]
    # Calculate cumulative sum of the label
    cum_label = np.sum(label) - np.cumsum(label)
    acc_step = cum_label[:-1] / (len(label) - np.arange(1, len(label)))
    
    plt.close('all')
    # Create two subplots with a shared x-axis
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    # Plot the violin plot of sim on the first subplot
    sns.violinplot(x=sim, hue=label, ax=ax1, fill=False, split=True)
    ax1.set_xlabel('Similarity')
    ax1.tick_params('y', colors='r')
    ax1.set_title('Similarity distributions when decoding correctly and incorrectly')
    # Plot the accuracy on the second subplot
    ax2.plot(sim[:-1], acc_step)
    ax2.set_ylabel('Acc')
    ax2.tick_params('y')
    ax2.set_xlabel('Similarity Threshold')
    ax2.set_title('Accuracy when considering the trials with similarity above a threshold')

    figure_name = figure_dir + f'{name_prepend}Acc_Percentage_Subj_{Subj_ID+1}.png'
    plt.savefig(figure_name)


def create_dir(path, CLEAR=False):
    if not os.path.exists(path):
        os.makedirs(path)
    if CLEAR:
        for file in os.listdir(path):
            os.remove(path + file)


def get_features_(feats_path_folder, video_id, smooth=True, playback_rate=None):
    # Using old features. For different playback rates, we upsample or downsample the features to match the length of eeg.
    with open(feats_path_folder + video_id + '_mask.pkl', 'rb') as f:
        feats = pickle.load(f)
    feats = np.concatenate(tuple(feats), axis=0)
    feats = clean_features(feats, smooth=smooth)
    len_seg_standard = 3600
    if playback_rate is None:
        feats = feats[:len_seg_standard, ...]
    elif playback_rate == 1.5:
        # We still play for 2 min, so the nb of frames is increased by 1.5 times
        nb_frames_faster = int(len_seg_standard * playback_rate)
        feats = feats[:nb_frames_faster, ...]
        # downsample to 3600 to match the length of eeg
        feats = scipy.signal.resample(feats, len_seg_standard, axis=0)
    elif playback_rate == 0.75:
        # We play the original 2 min video in 0.75x, so the number of frames is not changed but the video length is increased to 160s
        nb_frames_slower = len_seg_standard
        feats = feats[:nb_frames_slower, ...]
        # upsample to match the length of eeg
        feats = scipy.signal.resample(feats, 160*30, axis=0)
    else:
        raise ValueError('playback_rate should be None, 1.5 or 0.75')
    feats = np.expand_dims(feats, axis=2)
    return feats


def get_features(feats_path_folder, video_name, smooth=True, feature_name='ObjFlow'):
    # Using new features. For different playback rates, we re-extract features.
    if "speed" not in video_name:
        video_id = video_name[5:7]
        
        if '1.5' in video_name:
            video_name = video_id + '_speed1.5'
        else:
            video_name = video_id + '_baseline_S_C'
    with open(feats_path_folder + '/' + video_name + '.pkl', 'rb') as f:
        feats = pickle.load(f)
    feats = np.concatenate(tuple(feats[feature_name]), axis=0)
    feats = clean_features(feats, smooth=smooth)
    # len_seg = 3600 
    # feats = feats[:len_seg, ...]
    feats = np.expand_dims(feats, axis=2)
    return feats


def get_gaze(gaze_path, len_seg=None, expdim=True):
    gaze = np.load(gaze_path, allow_pickle=True)
    # interpolate missing values
    gaze = np.array([np.nan if x is None else x for x in gaze])
    gaze_clean = clean_features(gaze.astype(np.float64), smooth=False)
    gaze_clean = gaze_clean[:len_seg, :] if len_seg is not None else gaze_clean
    
    if expdim:
            gaze_clean = np.expand_dims(gaze_clean, axis=2)
            
    return gaze_clean


def get_eeg_eog(eeg_path, fsStim, bads, expdim=True, cut_off_sec=None):
    eeg_prepro, fs, _ = preprocessing(eeg_path, HP_cutoff = 0.5, AC_freqs=50, band=None, resamp_freqs=fsStim, bads=bads, eog=True, regression=False, normalize=True)
    eeg_channel_indices = mne.pick_types(eeg_prepro.info, eeg=True)
    eog_channel_indices = mne.pick_types(eeg_prepro.info, eog=True)
    eeg_downsampled, _ = eeg_prepro[eeg_channel_indices]
    eog_downsampled, _ = eeg_prepro[eog_channel_indices]
    if expdim:
        eeg_downsampled = np.expand_dims(eeg_downsampled.T, axis=2)
        eog_downsampled = np.expand_dims(eog_downsampled.T, axis=2)
    else:
        eeg_downsampled = eeg_downsampled.T
        eog_downsampled = eog_downsampled.T
    if cut_off_sec is not None:
        eeg_downsampled = eeg_downsampled[:cut_off_sec*fs, ...]
        eog_downsampled = eog_downsampled[:cut_off_sec*fs, ...]
    return eeg_downsampled, eog_downsampled, fs


def append_new_data(save_path, new_data_dict):
    with open(save_path, 'rb') as f:
        existing_data_dict = pickle.load(f)
    for key in new_data_dict:
        assert len(existing_data_dict[key]) == len(new_data_dict[key]), "Number of videos do not match."
        new_list = [np.concatenate((exist, new), axis=2) for exist, new in zip(existing_data_dict[key], new_data_dict[key])]
        existing_data_dict[key] = new_list
    with open(save_path, 'wb') as f:
        pickle.dump(existing_data_dict, f)
    print(f'Appended new data to {save_path}.')


def add_data_subj(data_folder, fsStim, bads, feats_path_folder):
    all_files_eeg = [f for f in os.listdir(data_folder) if f.endswith('.set')]
    all_files_gaze = [f for f in os.listdir(data_folder) if f.endswith('.npy')] 
    all_files_feats = os.listdir(feats_path_folder)

    video_names = [f[:-4] for f in all_files_eeg]
    variations = set([name for name in video_names])
    for variant in variations:
        eeg_files = [f for f in all_files_eeg if variant in f]
        gaze_files = [f for f in all_files_gaze if variant in f]
        feats_files = [f for f in all_files_feats if variant in f]
        eeg_files.sort()
        gaze_files.sort()
        feats_files.sort()
        eeg_videos = []
        eog_videos = []
        gaze_videos = []
        feat_videos = []
        for i in range(len(eeg_files)):
            eeg_path = os.path.join(data_folder, eeg_files[i])
            eeg_downsampled, eog_downsampled, _ = get_eeg_eog(eeg_path, fsStim, bads)
            gaze_path = os.path.join(data_folder, gaze_files[i])
            gaze = get_gaze(gaze_path)
            feat = get_features(feats_path_folder, eeg_files[i][:-4], smooth=True)
            eeg_videos.append(eeg_downsampled)
            eog_videos.append(eog_downsampled)
            gaze_videos.append(gaze)
            feat_videos.append(feat)
        data_dict = {'eeg': eeg_videos, 'eog': eog_videos, 'feat': feat_videos, 'gaze': gaze_videos} 
        save_path = os.path.join('data', f'{variant}.pkl')
        # check if file exists
        if os.path.exists(save_path):
            print(f'File {save_path} already exists. Appending the data of new subject.')
            append_new_data(save_path, data_dict)
        else:
            with open(save_path, 'wb') as f:
                pickle.dump(data_dict, f)
            print(f'Saved data to {save_path}.')


def org_data_all_subjs(subjects, bads_all, fsStim, feats_path_folder, ALLNEW=False):
    nb_subjs = len(subjects)
    data_folders = [rf"C:\Users\Myrth\Documents\Recordings\{subj}" for subj in subjects]

    if ALLNEW:
        # clean all files in data folder
        if os.path.exists('data'):
            files = glob.glob('data/*.pkl')
            for f in files:
                os.remove(f)
            print('Cleared existing data files in data folder.')

    if os.path.exists('data/video04_T1b_2.pkl'):
        # load the file to check how many subjects have been processed
        with open('data/video04_T1b_2.pkl', 'rb') as f:
            existing_data = pickle.load(f)
            nb_processed = existing_data['eeg'][0].shape[2]
        start_idx = nb_processed
        print(f'{nb_processed} subjects have been loaded. Resuming from subject {start_idx+1}.')
    else:
        start_idx = 0
        print('Starting from scratch.')
    
    for i in range(start_idx, nb_subjs):
        print(f'Processing subject {i+1}/{nb_subjs}...')
        print(data_folders[i])
        add_data_subj(data_folders[i], fsStim, bads_all[i], feats_path_folder)


def remove_shot_cuts_and_center(data, fs, time_points=None, remove_time=0, CENTER=True):
    
    T = data.shape[0]    
    
    if time_points is None:
        time_points = [0, T]
    nearby_idx = []
    for p in time_points:
        len_points = int(remove_time*fs)
        nearby_idx = nearby_idx + list(range(max(0, p-len_points), min(p+len_points, T)))
    nearby_idx = list(set(nearby_idx))
    data_clean = np.delete(data, nearby_idx, axis=0)
    if CENTER:
        data_clean = data_clean - np.mean(data_clean, axis=0)

    
    return data_clean


def check_alignment(subj_ID, video_ids, nb_points=500):
    eog_agg = []
    gaze_agg = []
    for video_id in video_ids:
        with open(f'data/{video_id}.pkl', 'rb') as f:
            data = pickle.load(f)
        eog_agg.extend(data['eog'])
        gaze_agg.extend(data['gaze'])
    eog_agg = [eog[:,:,subj_ID-1] for eog in eog_agg]
    gaze_agg = [gaze[:,:,subj_ID-1] for gaze in gaze_agg]

    nb_videos = len(eog_agg)
    nb_rows = 4
    nb_cols = 4
    fig, ax = plt.subplots(nb_rows, nb_cols, figsize=(15, 10), sharey=True)

    ax_flat = ax.flatten() 

    for i in range(nb_videos):
        eog_verti = eog_agg[i][:,0] - eog_agg[i][:,1]
        gaze_y = gaze_agg[i][:,1]

        #OLD
        # ax[i//nb_cols, i%nb_cols].plot(eog_verti[-nb_points:]/np.max(eog_verti[-nb_points:]), label='eog vertical')
        # ax[i//nb_cols, i%nb_cols].plot(gaze_y[-nb_points:]/np.max(gaze_y[-nb_points:]), label='gaze y')
        # ax[i//nb_cols, i%nb_cols].legend()

        # Plot data
        ax_flat[i].plot(eog_verti[-nb_points:] / np.nanmax(eog_verti[-nb_points:]), label='eog vertical')
        ax_flat[i].plot(gaze_y[-nb_points:] / np.nanmax(gaze_y[-nb_points:]), label='gaze y')
        
        
        # TITEL: Video ID toevoegen
        ax_flat[i].set_title(f"Video: {video_ids[i]}")
        
        # X-AS: Label toevoegen
        ax_flat[i].set_xlabel('samples')
        
        ax_flat[i].legend()
        plt.tight_layout(h_pad=3.0) #extra space in figure

    # check if figures/alignment folder exists
    if not os.path.exists('figures/alignment'):
        os.makedirs('figures/alignment')
    plt.savefig(f"figures/alignment/Subj_{subj_ID}_all_videos.png")


def calcu_gaze_velocity(gaze):
    _, D = gaze.shape
    if D > 2:
        gaze = gaze[:,:2]
    pos_diff = np.diff(gaze, axis=0, prepend=np.expand_dims(gaze[0,:], axis=0))
    gaze_velocity = np.sqrt(np.sum(pos_diff**2, axis=1, keepdims=True))
    return gaze_velocity


def calcu_gaze_vel_from_EOG(eog):
    eog_y = eog[:,0] - eog[:,1]
    eog_x = eog[:,2] - eog[:,3]
    eog_xy = np.stack((eog_x, eog_y), axis=1)
    gaze_velocity = calcu_gaze_velocity(eog_xy)
    return gaze_velocity
    

def refine_saccades(saccade_multisubj_list, blink_multisubj_list):
    saccade_multisubj_list = [saccade_multisubj.astype(bool) for saccade_multisubj in saccade_multisubj_list]
    blink_multisubj_list = [blink_multisubj.astype(bool) for blink_multisubj in blink_multisubj_list]
    saccade_multisubj_list = [np.logical_xor(np.logical_and(saccade_multisubj, blink_multisubj), saccade_multisubj) for saccade_multisubj, blink_multisubj in zip(saccade_multisubj_list, blink_multisubj_list)]
    saccade_multisubj_list = [saccade.astype(float) for saccade in saccade_multisubj_list]
    return saccade_multisubj_list


def remove_saccade(datalist, Sacc, remove_before=15, remove_after=30):
    T = Sacc.shape[0]
    # transform the saccade into a binary mask
    Sacc = Sacc > 0.5
    # find the indices of the points around the saccade
    idx_remove = np.where(Sacc)[0]
    idx_remove = np.concatenate([np.arange(i-remove_before, i+remove_after+1) for i in idx_remove])
    # remove the repeated indices and the indices out of the range
    idx_remove = np.unique(idx_remove)
    idx_remove = idx_remove[(idx_remove>=0) & (idx_remove<T)]
    # remove the time points around the saccade
    datalist = [np.delete(data, idx_remove, axis=0) for data in datalist]
    return datalist


def interpolate_blinks(ts, blinks):
    '''
    Interpolate the time series around the blinks indicated by the binary mask
    '''
    time_series = copy.deepcopy(ts)
    # If the time series is 3D, replicate the blinks along the second dimension
    if time_series.shape[1] != blinks.shape[1]:
        blinks = np.tile(blinks, (1, time_series.shape[1], 1))
    # Transform the blinks into a binary mask
    blinks = blinks > 0.5
    # Set the indices of the blinks to NaN
    time_series[blinks] = np.nan
    if np.ndim(time_series) == 2:
        time_series = clean_features(time_series, smooth=False)
    else:
        for i in range(time_series.shape[2]):
            time_series[:,:,i] = clean_features(time_series[:,:,i], smooth=False)
    return time_series



#tuned to ignore gaze data for now
def prepare_data_subj(Subj_ID, video_id, fs):
    # print("video id", video_id)
    with open(os.path.join('data', f'{video_id}.pkl'), 'rb') as f:
        data_dict = pickle.load(f)
    eeg_list = [data[:,:,Subj_ID-1] for data in data_dict['eeg']]
    eog_list = [data[:,:,Subj_ID-1] for data in data_dict['eog']]
    # gaze_list = [data[:,:,Subj_ID-1] for data in data_dict['gaze']]
    feats_list = [data[:,:,Subj_ID-1] for data in data_dict['feat']]

    # gaze_coords_list = [gaze[:,0:2] for gaze in gaze_list]
    # saccade_list = [np.expand_dims(gaze[:,2], axis=1) for gaze in gaze_list]
    # blink_list = [np.expand_dims(gaze[:,3], axis=1) for gaze in gaze_list]
    # saccade_list = refine_saccades(saccade_list, blink_list)
    # gaze_velocity_list = [calcu_gaze_velocity(gaze) for gaze in gaze_list]
    objflow_list = [np.expand_dims(feats[:,8], axis=1) for feats in feats_list]
    eeg_reg_list = [regress_out(eeg, eog) for eeg, eog in zip(eeg_list, eog_list)]
    
    original_length = eeg_list[0].shape[0] #for the given video_id, before removing shot cuts (assuming all 4 content of the eeg_list have the same length)
    

    eeg_list = [remove_shot_cuts_and_center(d, fs, remove_time=0) for d in eeg_list]
    eog_list = [remove_shot_cuts_and_center(d, fs, remove_time=0) for d in eog_list]
    # gaze_coords_list = [remove_shot_cuts_and_center(d, fs, remove_time=0) for d in gaze_coords_list]
    # saccade_list = [remove_shot_cuts_and_center(d, fs, remove_time=0, CENTER=False) for d in saccade_list]
    # blink_list = [remove_shot_cuts_and_center(d, fs, remove_time=0, CENTER=False) for d in blink_list]
    # gaze_velocity_list = [remove_shot_cuts_and_center(d, fs, remove_time=0) for d in gaze_velocity_list]
    objflow_list = [remove_shot_cuts_and_center(d, fs, remove_time=0) for d in objflow_list]
    eeg_reg_list = [remove_shot_cuts_and_center(d, fs, remove_time=0) for d in eeg_reg_list]
    data_multimod_dict = {'EEG': eeg_list, 'EOG': eog_list, 'EEG-EOG': eeg_reg_list}
    #OLD: data_multimod_dict = {'EEG': eeg_list, 'EOG': eog_list, 'GAZE': gaze_coords_list, 'SACC': saccade_list, 'BLINK': blink_list, 'GAZE_V': gaze_velocity_list, 'EEG-EOG': eeg_reg_list}
    return data_multimod_dict, objflow_list, original_length

def aggregate_videos(selected_videos, Subj_ID, fs, ThreeD=False):
    '''
    Aggregate data from multiple variants for a given subject.
    Outputs:
    data_agg: dictionary containing aggregated data (a list of arrays corresponding to videos ordered by conditions) for each modality
    objflow_agg: list of aggregated object flow features
    '''
    data_agg = {'EEG': [], 'EOG': [],  'EEG-EOG': []} #left out for the moment: 'GAZE': [], 'SACC': [], 'BLINK': [], 'GAZE_V': [],
    objflow_agg = []
    for video_id in selected_videos:
        data_multimod_dict, objflow_list = prepare_data_subj(Subj_ID, video_id, fs)
        for key in data_agg:
            data_agg[key].extend(data_multimod_dict[key])
        objflow_agg.extend(objflow_list)
    if ThreeD:
        for key in data_agg:
            data_agg[key] = [np.expand_dims(data, axis=2) for data in data_agg[key]]
    return data_agg, objflow_agg

def aggregate_variants_allsubjs(selected_variants, fs, nb_subjs):
    data_agg_allsubjs, objflow_agg = aggregate_variants(selected_variants, Subj_ID=1, fs=fs, ThreeD=True)
    for subj_ID in range(1, nb_subjs):
        data_agg_subj, _ = aggregate_variants(selected_variants, Subj_ID=subj_ID+1, fs=fs, ThreeD=True)
        for key in data_agg_allsubjs:
            data_agg_allsubjs[key] = [np.concatenate((data_agg_allsubjs[key][i], data_agg_subj[key][i]), axis=2) for i in range(len(data_agg_allsubjs[key]))]
    return data_agg_allsubjs, objflow_agg

#OLD VERSION
#changes: here focus was on: of every video you have multiple variants
#now: we want to take all train or all test data
# def aggregate_videos(selected_videos, variants, Subj_ID, fs, ThreeD=False):
#     '''
#     Aggregate data from multiple videos under all variant conditions for a given subject.
#     Outputs:
#     data_agg: dictionary containing aggregated data (a list of arrays corresponding to videos ordered by selected_videos) for each modality
#     '''
#     data_agg = {'EEG': [], 'EOG': [], 'GAZE': [], 'SACC': [], 'BLINK': [], 'GAZE_V': [], 'EEG-EOG': []}
#     objflow_agg = []
#     for variant in variants:
#         data_multimod_dict, objflow_list = prepare_data_subj(Subj_ID, variant, fs)
#         for key in data_agg:
#             data_agg[key].extend([data_multimod_dict[key][i] for i in selected_videos])
#         objflow_agg.extend([objflow_list[i] for i in selected_videos])
#     if ThreeD:
#         for key in data_agg:
#             data_agg[key] = [np.expand_dims(data, axis=2) for data in data_agg[key]]
#     return data_agg, objflow_agg


#stond subbel in utils: de andere lichtjes andere versie paste beter
# def aggregate_videos(selected_videos, Subj_ID, fs, ThreeD=False):
#     '''
#     Aggregate data from multiple videos under all variant conditions for a given subject.
#     Outputs:
#     data_agg: dictionary containing aggregated data (a list of arrays corresponding to videos ordered by selected_videos) for each modality
#     '''
#     data_agg = {'EEG': [], 'EOG': [], 'GAZE': [], 'SACC': [], 'BLINK': [], 'GAZE_V': [], 'EEG-EOG': []}
#     objflow_agg = []
#     for video_id in selected_videos:
#         data_multimod_dict, objflow_list = prepare_data_subj(Subj_ID, video_id, fs)
#         for key in data_agg:
#             data_agg[key].extend([data_multimod_dict[key][i] for i in selected_videos])
#         objflow_agg.extend([objflow_list[i] for i in selected_videos])
#     if ThreeD:
#         for key in data_agg:
#             data_agg[key] = [np.expand_dims(data, axis=2) for data in data_agg[key]]
#     return data_agg, objflow_agg

def aggregate_videos_allsubjs(selected_videos, variants, nb_subjs, fs):
    data_agg_allsubjs, objflow_agg = aggregate_videos(selected_videos, variants, Subj_ID=1, fs=fs, ThreeD=True)
    for subj_ID in range(1, nb_subjs):
        data_agg_subj, _ = aggregate_videos(selected_videos, variants, Subj_ID=subj_ID+1, fs=fs, ThreeD=True)
        for key in data_agg_allsubjs:
            data_agg_allsubjs[key] = [np.concatenate((data_agg_allsubjs[key][i], data_agg_subj[key][i]), axis=2) for i in range(len(data_agg_allsubjs[key]))]
    return data_agg_allsubjs, objflow_agg

def aggregate_subjects(selected_subjects, variants, fs, ThreeD=False, Concat_Videos=False):
    '''Aggregate data from multiple subjects under all variant conditions.'''
    data_agg = {'EEG': [], 'EOG': [], 'GAZE': [], 'SACC': [], 'BLINK': [], 'GAZE_V': [], 'EEG-EOG': []}
    objflow_agg = []
    for variant in variants:
        for subj_ID in selected_subjects:
            data_multimod_dict, objflow_list = prepare_data_subj(subj_ID, variant, fs)
            for key in data_agg:
                if Concat_Videos:
                    data_agg[key].append(np.concatenate(data_multimod_dict[key], axis=0))
                else:
                    data_agg[key].extend(data_multimod_dict[key])
            if Concat_Videos:
                objflow_agg.append(np.concatenate(objflow_list, axis=0))
            else:
                objflow_agg.extend(objflow_list)
    if ThreeD:
        for key in data_agg:
            data_agg[key] = [np.expand_dims(data, axis=2) for data in data_agg[key]]
    return data_agg, objflow_agg

def detect_fixations(gaze_data, eps=10, min_samples=5, blink_data=None, saccade_data=None, nb_nearby_samples=3):
    # Apply clustering
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(gaze_data)
    labels = clustering.labels_
    # Find the largest cluster (likely the fixation point)
    if len(set(labels)) > 1:  # More than just noise
        label_counts = Counter(labels)
        # Exclude noise points (label -1) from consideration
        if -1 in label_counts:
            del label_counts[-1]
        if label_counts:  # If there are any clusters left
            largest_cluster_label = label_counts.most_common(1)[0][0]
            fixation_points = gaze_data[labels == largest_cluster_label]
        else:  # All points were noise
            largest_cluster_label = -1
            fixation_points = np.array([])
    else:  # Only one label (either all noise or all one cluster)
        largest_cluster_label = labels[0]
        fixation_points = gaze_data
    # Create mask for points to discard
    mask_to_discard = labels != largest_cluster_label
    # Incorporate blink and saccade information if provided
    if blink_data is not None and saccade_data is not None:
        blink_data = np.squeeze(blink_data.astype(bool))
        saccade_data = np.squeeze(saccade_data.astype(bool))
        mask_to_discard = mask_to_discard & ~blink_data | saccade_data
    # Add time window before and after each detected non-fixation point
    original_mask = mask_to_discard.copy()
    for j in range(1, nb_nearby_samples + 1):
        # Handle boundary conditions
        if j < len(mask_to_discard):
            # Shift mask forward to affect points before
            mask_to_discard[j:] |= original_mask[:-j]
        if j < len(mask_to_discard):
            # Shift mask backward to affect points after
            mask_to_discard[:-j] |= original_mask[j:]
    return mask_to_discard, fixation_points, original_mask

gaze_ratios= []

def plot_fixation_results(subj_ID, video_ids, eps=10, min_samples=5, nb_nearby_samples=3, figsize=(15, 10), subplot_shape=None, screen_res=(1920, 1080)):    
    
    #get gaze
    gaze_agg = []
    for video_id in video_ids:
        with open(f'data/{video_id}.pkl', 'rb') as f:
            data = pickle.load(f)
        gaze_agg.extend(data['gaze'])    
    gaze_agg = [gaze[:,:,subj_ID-1] for gaze in gaze_agg]
    nb_videos = len(gaze_agg)


    # Calculate subplot grid if not provided
    if subplot_shape is None:
        cols = int(np.ceil(np.sqrt(nb_videos)))
        rows = int(np.ceil(nb_videos / cols))
    else:
        rows, cols = subplot_shape
    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex=True, sharey=True)

    # Convert axes to array for easier indexing if there's only one subplot
    if nb_videos == 1:
        axes = np.array([axes])
    # Flatten axes for easier iteration
    if rows > 1 and cols > 1:
        axes = axes.flatten()
    

    #REAL FUNCTION
    gaze_ratios=[]
    
    for i in range(nb_videos):
        if i < len(axes):  # Ensure we don't exceed the number of subplots
            gaze_xy = gaze_agg[i][:,:2] #first 2 element= x,y coordinates
            gaze_saccade = gaze_agg[i][:,2].astype(bool) # third element are the saccades
            gaze_blink = gaze_agg[i][:,3].astype(bool) #fourth element the blinks
            
            # Detect fixations
            mask_to_discard, fixation_points, original_mask = detect_fixations(
                gaze_xy, eps=eps, min_samples=min_samples,
                blink_data=gaze_blink, saccade_data=gaze_saccade,
                nb_nearby_samples=nb_nearby_samples
            )
            # Plot all gaze points
            axes[i].scatter(gaze_xy[:, 0], gaze_xy[:, 1], c='lightgray', s=5)
            # Plot blinks if available
            if gaze_blink is not None and np.any(gaze_blink):
                axes[i].scatter(gaze_xy[gaze_blink][:, 0], gaze_xy[gaze_blink][:, 1], 
                                c='blue', s=5, label='Blink')
            # Plot fixations
            if len(fixation_points) > 0:
                axes[i].scatter(fixation_points[:, 0], fixation_points[:, 1], 
                                c='red', s=10, label='Fixated')
            # Set plot properties
            axes[i].set_xlabel('X Coordinate [pixels]') 
            axes[i].set_ylabel('Y Coordinate [pixels]') 
            axes[i].set_xlim(0, screen_res[0])
            axes[i].set_ylim(0, screen_res[1])
            axes[i].invert_yaxis()  # Flip y-axis to match screen coordinates
            axes[i].set_aspect('equal', adjustable='box')
            # Add legend to first subplot only
            if i == 0:
                axes[i].legend()
            # Add title with discard ratio
            discard_ratio = sum(mask_to_discard)/len(gaze_xy) if len(gaze_xy) > 0 else 0
            detected_ratio = sum(original_mask)/len(gaze_xy) if len(gaze_xy) > 0 else 0
            # axes[i].set_title(f"gaze shifts (%): {detected_ratio:.2f}\n discarded points (%): {discard_ratio:.2f}")
            
            # Add title with video id
            video_label = video_ids[i] if i < len(video_ids) else f"video_{i+1}"
            axes[i].set_title(video_label)

            gaze_ratios.append(1-detected_ratio)

                      
            
        
    # Hide any unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout(pad=2.5)
    # plt.subtitle(f"Video {video_id}", fontsize=16, y=1.02)

    gaze_fix_level= sum(gaze_ratios)/nb_videos
    
    
    return fig, gaze_fix_level
