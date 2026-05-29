import numpy as np
import tqdm

import numpy as np
from tqdm import tqdm
import algo
import matplotlib.pyplot as plt

#code for the permutation test used in CCA

def plot_null_distribution(perm_results):
    all_perm_values = perm_results.flatten()

    plt.figure(figsize=(8, 5))

    plt.hist(all_perm_values, bins=50)

    plt.xlabel('Correlation')
    plt.ylabel('Count')
    plt.title('Null distribution (all permutations and components)')
    plt.legend()

    plt.show()

def permute_segments(feature_segments):
    idx = np.random.permutation(len(feature_segments))
    return [feature_segments[i] for i in idx]

def calculate_sig(res_trials, p_value=0.05):
    
    res_trials = np.sort(np.abs(res_trials).ravel())

    sig_idx = int((1 - p_value) * len(res_trials))

    return res_trials[sig_idx]


def permutation_test(eeg_segments,feature_segments, V_eeg, V_stim, n_permutations=1000):
    n_components = 5
    perm_results = np.zeros((n_permutations, n_components))
    fsStim=30

    for i in tqdm(range(n_permutations)):

        # Randomly permute feature segments
        permuted_features = permute_segments(feature_segments)

        # Compute CCA
        cca = algo.CanonicalCorrelationAnalysis(fsStim, L_EEG=3, L_Stim=15, offset_EEG=1, offset_Stim=0) 
        corr_coeffs, _ = cca.cal_corr_coe_trials(eeg_segments, permuted_features, V_eeg, V_stim, avg=False)

        
        corr_coeffs_mean = np.mean(corr_coeffs, axis=0)
        perm_results[i] = corr_coeffs_mean
    
    # plot_null_distribution(perm_results)
    
    sig_level= calculate_sig(perm_results, p_value=0.05) #5% omdat we absolute waarde genomen hebben

    return sig_level

