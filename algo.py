import numpy as np
import copy
import random
from sklearn.covariance import LedoitWolf
from tqdm import tqdm
from numpy import linalg as LA
from scipy.linalg import eig, eigh, sqrtm, lstsq, block_diag
from scipy.stats import pearsonr
import utils
import matplotlib.pyplot as plt


class CanonicalCorrelationAnalysis:
    def __init__(self, fs, L_EEG, L_Stim, offset_EEG=0, offset_Stim=0, n_components=5, regularization='lwcov', message=True, signifi_level=True, p_value=0.05, EEG_masked=None, Stim_masked=None):
        '''
        fs: Sampling rate
        L_EEG/L_Stim: If use (spatial-) temporal filter, the number of taps
        offset_EEG/offset_Stim: If use (spatial-) temporal filter, the offset of time lags
        n_components: Number of components to be returned
        regularization: Regularization of the estimated covariance matrix
        message: Print out the results if True
        signifi_level: Calculate the significance level if True
        p_value: For calculating significance level
        '''
        self.fs = fs
        self.L_EEG = L_EEG
        self.L_Stim = L_Stim
        self.offset_EEG = offset_EEG
        self.offset_Stim = offset_Stim
        self.n_components = n_components
        self.regularization = regularization
        self.message = message
        self.signifi_level = signifi_level
        self.p_value = p_value
        self.EEG_masked = EEG_masked
        self.Stim_masked = Stim_masked
        self.MASK = True if EEG_masked is not None and Stim_masked is not None else False

    def apply_mask(self, X, Y=None):
        
        idx_not_nan = ~np.isnan(X).any(axis=1)
        if Y is not None:
            idx_not_nan = idx_not_nan & ~np.isnan(Y).any(axis=1)
            Y = Y[idx_not_nan, :]
        rt_of_not_nan = np.sum(idx_not_nan)/X.shape[0]
        X = X[idx_not_nan, :]
        return X, Y, rt_of_not_nan

    def fit(self, X, Y):
        if np.ndim(Y) == 1:
            Y = np.expand_dims(Y, axis=1)
        T, Dx = X.shape
        _, Dy = Y.shape
        Lx = self.L_EEG
        Ly = self.L_Stim
        n_components = self.n_components
        mtx_X = utils.block_Hankel(X, Lx, self.offset_EEG)
        mtx_Y = utils.block_Hankel(Y, Ly, self.offset_Stim)
        # print("mtx_X shape:", mtx_X.shape)
        # print("mtx_Y shape:", mtx_Y.shape)
        mtx_X, mtx_Y, rt_of_not_nan = self.apply_mask(mtx_X, mtx_Y)
        dim_list_X = [Dx*Lx]
        dim_list_Y = [Dy*Ly]
        # compute covariance matrices
        Rx, _ = utils.get_cov_mtx(mtx_X, dim_list_X, self.regularization)
        Ry, _ = utils.get_cov_mtx(mtx_Y, dim_list_Y, self.regularization)
        covXY = np.cov(mtx_X, mtx_Y, rowvar=False)
        Rxy = covXY[:Dx*Lx,Dx*Lx:Dx*Lx+Dy*Ly]
        Ryx = covXY[Dx*Lx:Dx*Lx+Dy*Ly,:Dx*Lx]
        invRx = utils.PCAreg_inv(Rx, LA.matrix_rank(Rx))
        invRy = utils.PCAreg_inv(Ry, LA.matrix_rank(Ry))
        A = invRx@Rxy@invRy@Ryx
        B = invRy@Ryx@invRx@Rxy
        # lam of A and lam of B should be the same
        # can be used as a preliminary check for correctness
        # the correlation coefficients are already available by taking sqrt of the eigenvalues: corr_coe = np.sqrt(lam[:K_regu])
        # or we do the following to obtain transformed X and Y and calculate corr_coe from there
        Lam, V_A = utils.eig_sorted(A)
        _, V_B = utils.eig_sorted(B)
        Lam = np.real(Lam[:n_components])
        V_A = np.real(V_A[:,:n_components])
        V_B = np.real(V_B[:,:n_components])
        # mtx_X and mtx_Y should be centered according to the definition. But since we calculate the correlation coefficients, it does not matter.
        X_trans = mtx_X@V_A
        Y_trans = mtx_Y@V_B
        corr_coe = np.array([np.corrcoef(X_trans[:,k], Y_trans[:,k])[0,1] for k in range(n_components)])
        V_A[:,corr_coe<0] = -1*V_A[:,corr_coe<0]
        corr_coe[corr_coe<0] = -1*corr_coe[corr_coe<0]
        return corr_coe, V_A, V_B, rt_of_not_nan

    def forward_model(self, X, V_A):
        mtx_X = utils.block_Hankel(X, self.L_EEG, self.offset_EEG)
        mtx_X, _, _ = self.apply_mask(mtx_X)
        F = mtx_X.T@mtx_X@V_A@LA.inv(V_A.T@mtx_X.T@mtx_X@V_A) # DLxK
        F = utils.F_organize(F, self.L_EEG, self.offset_EEG)
        return F

    def get_transformed_data(self, X, Y, V_A, V_B):
        '''
        Get the transformed data
        X: EEG or other data modalities; V_A: filters for X
        Y: features; V_B: filters for Y
        C: competing features
        '''
        mtx_X = utils.block_Hankel(X, self.L_EEG, self.offset_EEG)
        mtx_Y = utils.block_Hankel(Y, self.L_Stim, self.offset_Stim)
        mtx_X, mtx_Y, rt_of_not_nan = self.apply_mask(mtx_X, mtx_Y)
        mtx_X_centered = mtx_X - np.mean(mtx_X, axis=0, keepdims=True)
        mtx_Y_centered = mtx_Y - np.mean(mtx_Y, axis=0, keepdims=True)
        X_trans = mtx_X_centered@V_A
        Y_trans = mtx_Y_centered@V_B
        return X_trans, Y_trans, rt_of_not_nan

    def cal_corr_coe(self, X, Y, V_A=None, V_B=None):
        '''
        Same as get_corr_coe but with the input of the data and the filters
        '''
        if V_A is None:
            X_trans, Y_trans = X, Y
            rt_of_not_nan = None
        else:
            X_trans, Y_trans, rt_of_not_nan = self.get_transformed_data(X, Y, V_A, V_B)
        
        corr_coe = np.array([np.corrcoef(X_trans[:,k], Y_trans[:,k])[0,1] for k in range(self.n_components)]) # (n_components,)
        
        return corr_coe, rt_of_not_nan

    def cal_corr_coe_trials(self, X_trials, Y_trials, V_A=None, V_B=None, avg=True):
        
        corr_coe_rts = [self.cal_corr_coe(X, Y, V_A, V_B) for X, Y in zip(X_trials, Y_trials)]

        #split the tuple output of cal_corr_coe into two lists
        corr_coe_trials = [stats[0] for stats in corr_coe_rts]
        rts_trials = [stats[1] for stats in corr_coe_rts]

        corr_coe = np.stack(corr_coe_trials, axis=0) #shape: number of trials x n_components (canonical)
        rts_of_not_nan = np.stack(rts_trials, axis=0)

        if avg:
            corr_coe = np.mean(corr_coe, axis=0)
            rts_of_not_nan = np.mean(rts_of_not_nan, axis=0)

        return corr_coe, rts_of_not_nan

    def get_start_points(self, T, trial_len, BOOTSTRAP, BTfactor=10, overlap=0.9, given_start_points=None, seed=None):
        assert T-trial_len*self.fs >= 0, f"The trial length is too long. T: {T}, trial_len*fs: {trial_len*self.fs}"
        if given_start_points is None:
            if BOOTSTRAP:
                nb_trials = min(T//self.fs//trial_len*BTfactor, 200)
                if seed is None:
                    # seed = random.randint(0, 1e6)
                    seed = 71
                rgn = np.random.RandomState(seed)
                start_points = rgn.randint(0, T-trial_len*self.fs, size=nb_trials)
                start_points = np.sort(start_points)
                
            else:
                start_points = np.array(range(0, T - T%(self.fs*trial_len), round(self.fs*trial_len*(1-overlap))))
        else:
            start_points = given_start_points
        return start_points

    def cal_corr_compete_trials(self, X, Y_att, V_X, V_Y, BOOTSTRAP, trial_len, given_start_points=None, SEED=None, BTfactor=10, overlap=0.9, SIGLEVEL=False, nb_compete=1):
        X_trans, Y_att_trans, _ = self.get_transformed_data(X, Y_att, V_X, V_Y)
        T = X_trans.shape[0]
        mtx_X = utils.block_Hankel(X, self.L_EEG, self.offset_EEG)
        mtx_Y = utils.block_Hankel(Y_att, self.L_Stim, self.offset_Stim)
        _, mtx_Y, _ = self.apply_mask(mtx_X, mtx_Y)
        if T-trial_len*self.fs >= 0:
            start_points = self.get_start_points(T, trial_len, BOOTSTRAP, BTfactor, overlap, given_start_points, SEED)
            # Note: the data has been transformed
            X_trans_trials = utils.into_trials(X_trans, self.fs, trial_len, start_points=start_points)
            Y_att_trans_trials = utils.into_trials(Y_att_trans, self.fs, trial_len, start_points=start_points)
            Y_att_trials = utils.into_trials(mtx_Y, self.fs, trial_len, start_points=start_points)
            # Y_compete_trans_trials = utils.shift_trials(Y_att_trans_trials)
            X_trans_trials, Y_att_trans_trials, Y_compete_trans_trials = utils.match_mismatch_pairs(X_trans_trials, Y_att_trans_trials, nb_compete)
        else:
            print("Warning: trial length is longer than the data length. Use the whole data as one trial.")
            start_points = np.array([0])
            X_trans_trials = [X_trans]
            Y_att_trans_trials = [Y_att_trans]
            Y_att_trials = [mtx_Y]
            Y_compete_trans_trials = [np.concatenate((Y_att_trans[T//2:,:], Y_att_trans[:T//2,:]), axis=0)]
        corr_att_trials, _ = self.cal_corr_coe_trials(X_trans_trials, Y_att_trans_trials, avg=False)
        corr_compete_trials, _ = self.cal_corr_coe_trials(X_trans_trials, Y_compete_trans_trials, avg=False)
        Y_agg = [np.sum(t) for t in Y_att_trials]
        if SIGLEVEL:
            acc_sig_level, corr_sig_level = self.permutation_test_trials(X_trans_trials, Y_att_trans_trials, Y_compete_trans_trials)
        else:
            acc_sig_level, corr_sig_level = None, None
        return corr_att_trials, corr_compete_trials, Y_agg, acc_sig_level, corr_sig_level, start_points
    
    def cal_corr_compete_trials_MM(self, X, Y_att, V_X, V_Y, BOOTSTRAP, trial_len, given_start_points=None, SEED=None, BTfactor=10, overlap=0, SIGLEVEL=True, nb_compete=1):
        X_trans, Y_att_trans, _ = self.get_transformed_data(X, Y_att, V_X, V_Y)
        T = X_trans.shape[0]
        mtx_X = utils.block_Hankel(X, self.L_EEG, self.offset_EEG)
        mtx_Y = utils.block_Hankel(Y_att, self.L_Stim, self.offset_Stim)
        _, mtx_Y, _ = self.apply_mask(mtx_X, mtx_Y)
        if T-trial_len*self.fs >= 0:
            start_points = self.get_start_points(T, trial_len, BOOTSTRAP, BTfactor, overlap, given_start_points, SEED)
            # print(start_points)
            # Note: the data has been transformed
            X_trans_trials = utils.into_trials(X_trans, self.fs, trial_len, start_points=start_points)
            Y_att_trans_trials = utils.into_trials(Y_att_trans, self.fs, trial_len, start_points=start_points)
            Y_att_trials = utils.into_trials(mtx_Y, self.fs, trial_len, start_points=start_points)
            # Y_compete_trans_trials = utils.shift_trials(Y_att_trans_trials)
            X_trans_trials, Y_att_trans_trials, Y_compete_trans_trials = utils.match_mismatch_pairs(X_trans_trials, Y_att_trans_trials, nb_compete)
        else:
            print("Warning: trial length is longer than the data length. Use the whole data as one trial.")
            start_points = np.array([0])
            X_trans_trials = [X_trans]
            Y_att_trans_trials = [Y_att_trans]
            Y_att_trials = [mtx_Y]
            Y_compete_trans_trials = [np.concatenate((Y_att_trans[T//2:,:], Y_att_trans[:T//2,:]), axis=0)]

        corr_att_trials, _ = self.cal_corr_coe_trials(X_trans_trials, Y_att_trans_trials, avg=False)
        # print(corr_att_trials.shape)
        corr_compete_trials, _ = self.cal_corr_coe_trials(X_trans_trials, Y_compete_trans_trials, avg=False)
        # print(corr_compete_trials.shape)
        Y_agg = [np.sum(t) for t in Y_att_trials]


        if SIGLEVEL:
            acc_sig_level, corr_sig_level = self.permutation_test_trials_MM(X_trans_trials, Y_att_trans_trials, Y_compete_trans_trials)
        else:
            acc_sig_level, corr_sig_level = None, None
        return corr_att_trials, corr_compete_trials, Y_agg, acc_sig_level, corr_sig_level, start_points

    def cal_corr_compete_trials_MM2(self, X, Y_att, V_X, V_Y, SIGLEVEL=False, nb_compete=1):
        '''
        Match/mismatch correlation for data that is already split into segments.
        X and Y_att are expected to be lists of equally sized segments.
        '''
        assert len(X) == len(Y_att), "X and Y_att must contain the same number of segments."

        X_trans_trials = []
        Y_att_trans_trials = []
        Y_att_trials = []

        for segment_X, segment_Y in zip(X, Y_att):
            X_trans, Y_att_trans, _ = self.get_transformed_data(segment_X, segment_Y, V_X, V_Y)
            mtx_X = utils.block_Hankel(segment_X, self.L_EEG, self.offset_EEG)
            mtx_Y = utils.block_Hankel(segment_Y, self.L_Stim, self.offset_Stim)
            _, mtx_Y, _ = self.apply_mask(mtx_X, mtx_Y)

            X_trans_trials.append(X_trans)
            Y_att_trans_trials.append(Y_att_trans)
            Y_att_trials.append(mtx_Y)

        X_trans_trials, Y_att_trans_trials, Y_compete_trans_trials = utils.match_mismatch_pairs(
            X_trans_trials, Y_att_trans_trials, nb_compete
        )

        corr_att_trials, _ = self.cal_corr_coe_trials(X_trans_trials, Y_att_trans_trials, avg=False)
        corr_compete_trials, _ = self.cal_corr_coe_trials(X_trans_trials, Y_compete_trans_trials, avg=False)
        Y_agg = [np.sum(t) for t in Y_att_trials]
        start_points = np.arange(len(X_trans_trials))

        if SIGLEVEL:
            acc_sig_level, corr_sig_level = self.permutation_test_trials_MM(X_trans_trials, Y_att_trans_trials, Y_compete_trans_trials)
        else:
            acc_sig_level, corr_sig_level = None, None
        return corr_att_trials, corr_compete_trials, Y_agg, acc_sig_level, corr_sig_level, start_points
    
    def cal_corr_compete_own_segments(self, X, Y_att, V_X, V_Y, SIGLEVEL=False):
        X_trans_trials = []
        Y_att_trans_trials = []
        

        for segment_X, segment_Y in zip(X,Y_att):    
                
            X_trans, Y_att_trans, _ = self.get_transformed_data(segment_X, segment_Y, V_X, V_Y)
            X_trans_trials.append(X_trans)
            Y_att_trans_trials.append(Y_att_trans)

        
        if SIGLEVEL:
            acc_sig_level, corr_sig_level, CC12_sig_level = self.permutation_test_trials(X_trans_trials, Y_att_trans_trials, None)
        else:
            acc_sig_level, corr_sig_level = None, None
        return acc_sig_level, corr_sig_level, CC12_sig_level

    def permutation_test(self, X, Y, V_A, V_B, nb_permu=200, PHASE_SCRAMBLE=False, block_len=1, X_trans=None, Y_trans=None):
        '''
        Permutation test for the correlation coefficients. Use phase scrambling or block shuffling.
        '''
        corr_coe_topK = np.zeros((nb_permu, self.n_components))
        if X_trans is None and Y_trans is None:
            X_trans, Y_trans, _ = self.get_transformed_data(X, Y, V_A, V_B) 
        for i in tqdm(range(nb_permu)):
            X_shuffled = utils.shuffle_2D(X_trans, block_len) if not PHASE_SCRAMBLE else utils.phase_scramble_2D(X_trans)
            Y_shuffled = utils.shuffle_2D(Y_trans, block_len) if not PHASE_SCRAMBLE else utils.phase_scramble_2D(Y_trans)
            corr_coe_topK[i,:] = np.array([np.corrcoef(X_shuffled[:,k], Y_shuffled[:,k])[0,1] for k in range(self.n_components)])
        return corr_coe_topK
        
    def calculate_sig(self, res_trials):
        '''
        Calculate the significance level based on the results of the permutation test
        '''
        sig_idx = -int(res_trials.shape[0]*res_trials.shape[1]*self.p_value) if np.ndim(res_trials) ==2 else -int(res_trials.shape[0]*self.p_value)
        res_trials = np.sort(abs(res_trials), axis=None)
        return res_trials[sig_idx]

    def permutation_test_trials(self, X_trials, Y1_trials, Y2_trials, V_X=None, V_Y=None, nb_permu=1000):
        #acc_list = []
        corr_list = []
        for i in tqdm(range(nb_permu)):
            # randomly shuffle X_trials
            X_trials_shifted = copy.deepcopy(X_trials)
            shift_amount = random.randint(len(X_trials)//4, len(X_trials)//4*3)
            X_trials_shifted = X_trials_shifted[shift_amount:] + X_trials_shifted[:shift_amount]
            
            corr_X1_trials, _ = self.cal_corr_coe_trials(X_trials_shifted, Y1_trials, V_X, V_Y, avg=False)
            
            #corr_X2_trials, _ = self.cal_corr_coe_trials(X_trials_shifted, Y2_trials, V_X, V_Y, avg=False) --> comment out the parts of compete
            #acc, _, _ = utils.eval_mm(corr_X1_trials, corr_X2_trials, message=False)
            #acc_list.append(acc)
            corr_list.append(corr_X1_trials)
        #acc_permu = np.stack(acc_list, axis=0)
        corr_permu = np.concatenate(corr_list, axis=0)

        # Plotting the Null Distribution for Correlation
        plt.figure(figsize=(10, 6))
        plt.hist(corr_permu[:,0], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
        plt.title("Null Distribution of Correlations")
        plt.xlabel("Correlation Value")
        plt.ylabel("Frequency")
        plt.show()

        #acc_sig_level = self.calculate_sig(acc_permu)
        acc_sig_level= None #added
        corr_sig_level = self.calculate_sig(corr_permu)

    

        return acc_sig_level, corr_sig_level

    def permutation_test_trials_MM(self, X_trials, Y1_trials, Y2_trials, V_X=None, V_Y=None, nb_permu=100):
        acc_list = []
        corr_list = []
        for i in tqdm(range(nb_permu)):
            # randomly shuffle X_trials
            X_trials_shifted = copy.deepcopy(X_trials)
            shift_amount = random.randint(len(X_trials)//4, len(X_trials)//4*3)
            X_trials_shifted = X_trials_shifted[shift_amount:] + X_trials_shifted[:shift_amount]
            
            corr_X1_trials, _ = self.cal_corr_coe_trials(X_trials_shifted, Y1_trials, V_X, V_Y, avg=False)
            
            corr_X2_trials, _ = self.cal_corr_coe_trials(X_trials_shifted, Y2_trials, V_X, V_Y, avg=False) 
            acc, _, _ = utils.eval_mm(corr_X1_trials, corr_X2_trials, message=False)
            acc_list.append(acc)
            corr_list.append(corr_X1_trials)
        acc_permu = np.stack(acc_list, axis=0)
        corr_permu = np.concatenate(corr_list, axis=0)
        acc_sig_level = self.calculate_sig(acc_permu)
        corr_sig_level = self.calculate_sig(corr_permu)

        
        return acc_sig_level, corr_sig_level



class GeneralizedCCA:
    '''
    Perform GCCA on data of different subjects. If subjects have multi-modal data, then the data are concatenated along the channel axis.
    '''
    def __init__(self, fs, L, offset, n_components=5, regularization='lwcov', message=True, signifi_level=True, n_permu=500, p_value=0.05, save_W_perfold=True, EEG_list_masked=None):
        '''
        fs: Sampling rate
        L: If use (spatial-) temporal filter, the number of taps
        offset: If use (spatial-) temporal filter, the offset of the time lags
        leave_out: Number of pairs to leave out for leave-one-pair-out cross-validation
        n_components: Number of components to be returned
        regularization: Regularization of the estimated covariance matrix
        message: If print message
        signifi_level: If calculate significance level
        n_permu: Number of permutations for significance level calculation
        p_value: P-value for significance level calculation
        save_W_perfold: If save the weights per fold
        '''
        self.fs = fs
        self.L = L
        self.offset = offset
        self.n_components = n_components
        self.regularization = regularization
        self.message = message
        self.signifi_level = signifi_level
        self.n_permu = n_permu
        self.p_value = p_value
        self.save_W_perfold = save_W_perfold
        if self.save_W_perfold:
            self.test_list = []
            self.W_train_list = []
        self.EEG_list_masked = EEG_list_masked
        self.dim_list= None

    def apply_mask(self, X):
        idx_not_nan = ~np.isnan(X).any(axis=1)
        X = X[idx_not_nan, :]
        return X

    def fit(self, X_stack):
        '''
        Inputs:
        X_stack: stacked (along axis 2) data of different subjects
        Outputs:
        W_stack: weights with shape DLxNxn_components
        S: shared subspace with shape Txn_components
        F_stack: forward model with shape Dxn_components calculated from the shared subspace in the training set
        lam: eigenvalues, related to mean squared error (not used)
        '''
        T, D, N = X_stack.shape
        L = self.L
        dim_list_extended = [d*L for d in self.dim_list]*N if self.dim_list is not None else [D*L]*N
        # From [X1; X2; ... XN] to [X1 X2 ... XN]
        # each column represents a variable, while the rows contain observations
        X_list = [utils.block_Hankel(X_stack[:,:,n], L, self.offset) for n in range(N)]
        X = np.concatenate(tuple(X_list), axis=1)
        X = self.apply_mask(X) # remove rows with NaN
        X_center = X - np.mean(X, axis=0, keepdims=True)
        Rxx, _ = utils.get_cov_mtx(X, dim_list_extended, self.regularization)
        Dxx = np.zeros_like(Rxx)
        for n in range(N):
            Dxx[n*D*L:(n+1)*D*L, n*D*L:(n+1)*D*L] = Rxx[n*D*L:(n+1)*D*L, n*D*L:(n+1)*D*L]
        lam, W = eigh(Dxx, Rxx, subset_by_index=[0,self.n_components-1]) # automatically ascend
        Lam = np.diag(lam)
        # Right scaling
        W = W @ sqrtm(LA.inv(Lam.T @ W.T @ Rxx * T @ W @ Lam))
        # Shared subspace
        S = X_center@W@Lam
        # Forward models
        F_redun = T * Dxx @ W
        # Reshape W as (DL*n_components*N)
        W_stack = np.reshape(W, (N,D*L,-1))
        W_stack = np.transpose(W_stack, [1,0,2])
        F_redun_stack = np.reshape(F_redun, (N,D*L,-1))
        F_redun_stack = np.transpose(F_redun_stack, [1,0,2])
        F_stack = utils.F_organize(F_redun_stack, L, self.offset, avg=True)
        return W_stack, S, F_stack, lam

    def fit_corrca(self, X_stack):
        T, _, N = X_stack.shape
        X_list = [utils.block_Hankel(X_stack[:,:,n], self.L, self.offset) for n in range(N)]
        X_list = [self.apply_mask(X) for X in X_list] # remove rows with NaN
        X = np.stack(X_list, axis=2)
        X_center = X - np.mean(X, axis=0, keepdims=True)
        _, D, _ = X.shape
        Rw = np.zeros([D,D])
        for n in range(N):
            if self.regularization == 'lwcov':
                Rw += LedoitWolf().fit(X[:,:,n]).covariance_
            else:
                Rw += np.cov(np.transpose(X[:,:,n])) # Inside np.cov: observations in the columns
        if self.regularization == 'lwcov':
            Rt = N**2*LedoitWolf().fit(np.average(X, axis=2)).covariance_
        else:
            Rt = N**2*np.cov(np.transpose(np.average(X, axis=2)))
        Rb = (Rt - Rw)/(N-1)
        ISC, W = eigh(Rb, Rw, subset_by_index=[D-self.n_components,D-1])
        ISC = np.squeeze(np.fliplr(np.expand_dims(ISC, axis=0)))
        W = np.fliplr(W)
        # right scaling
        Lam = np.diag(1/(ISC*(N-1)+1))
        W = W @ sqrtm(LA.inv(Lam.T @ W.T @ Rt * T @ W @ Lam))
        # shared subspace
        S = np.sum(X_center, axis=2) @ W @ Lam
        # Forward models
        F_redun = T * Rw @ W / N
        F = utils.F_organize(F_redun, self.L, self.offset)
        return W, S, F, Lam

    def get_transformed_data(self, X_stack, W_stack):
        '''
        Get the transformed data
        '''
        _, _, N = X_stack.shape
        Hankellist = [np.expand_dims(self.apply_mask(utils.block_Hankel(X_stack[:,:,n], self.L, self.offset)), axis=2) for n in range(N)]
        Hankel_center = [hankel - np.mean(hankel, axis=0, keepdims=True) for hankel in Hankellist]
        X_center = np.concatenate(tuple(Hankel_center), axis=2)
        if W_stack is not None:
            if np.ndim (W_stack) == 2: # for correlated component analysis
                W_stack = np.expand_dims(W_stack, axis=1)
                W_stack = np.repeat(W_stack, N, axis=1)
            X_trans = np.einsum('tdn,dkn->tkn', X_center, np.transpose(W_stack, (0,2,1)))
        else:
            X_trans = X_center
        return X_trans

    def cal_avg_corr_coe(self, X_stack, W_stack=None):
        '''
        Calculate the inter-subject correlation (average pairwise correlation)
        '''
        if W_stack is None:
            X_trans = X_stack
        else:
            X_trans = self.get_transformed_data(X_stack, W_stack)
        _, _, N = X_trans.shape
        n_components = self.n_components
        corr_mtx_stack = np.zeros((N,N,n_components))
        avg_corr = np.zeros(n_components)
        for component in range(n_components):
            corr_mtx_stack[:,:,component] = np.corrcoef(X_trans[:,component,:], rowvar=False)
            avg_corr[component] = np.sum(corr_mtx_stack[:,:,component]-np.eye(N))/N/(N-1)
        return avg_corr

    def cal_avg_corr_coe_trials(self, X_trials, W_stack=None, avg=True):
        corr_coe_trials = [self.cal_avg_corr_coe(X, W_stack) for X in X_trials]
        corr_coe = np.stack(corr_coe_trials, axis=0)
        if avg:
            corr_coe = np.mean(corr_coe, axis=0)
        return corr_coe

    def get_trials(self, X, BOOTSTRAP, trial_len, given_start_points=None, BTfactor=10, overlap=0.9, SEED=42):
        T = X.shape[0]
        if T-trial_len*self.fs >= 0:
            if given_start_points is None:
                if BOOTSTRAP:
                    nb_trials = min(T//self.fs//trial_len*BTfactor, 200)
                    rgn = np.random.RandomState(SEED)
                    start_points = rgn.randint(0, T-trial_len*self.fs, size=nb_trials)
                    start_points = np.sort(start_points)
                else:
                    start_points = np.array(range(0, T - T%(self.fs*trial_len), round(self.fs*trial_len*(1-overlap))))
            else:
                start_points = given_start_points
            X_trials = utils.into_trials(X, self.fs, trial_len, start_points=start_points)
        else:
            print("Warning: trial length is longer than the data length. Use the whole data as one trial.")
            start_points = np.array([0])
            X_trials = [X]
        return X_trials, start_points

    def permutation_test(self, X_stack, W_stack, PHASE_SCRAMBLE=True, block_len=None):
        corr_coe_topK = np.empty((0, self.n_components))
        X_trans = self.get_transformed_data(X_stack, W_stack)
        for i in tqdm(range(self.n_permu)):
            X_shuffled = utils.shuffle_3D(X_trans, block_len) if not PHASE_SCRAMBLE else utils.phase_scramble_3D(X_trans)
            corr_coe = self.cal_avg_corr_coe(X_shuffled)
            corr_coe_topK = np.concatenate((corr_coe_topK, np.expand_dims(corr_coe, axis=0)), axis=0)
        return corr_coe_topK

    def permutation_test_trials(self, X_stack, W_stack, BOOTSTRAP, trial_len, given_start_points=None, BTfactor=10, overlap=0.9, SEED=42, PHASE_SCRAMBLE=True, block_len=None):
        corr_coe_topK = np.empty((0, self.n_components))
        X_trans = self.get_transformed_data(X_stack, W_stack)
        for i in tqdm(range(self.n_permu)):
            X_shuffled = utils.shuffle_3D(X_trans, block_len) if not PHASE_SCRAMBLE else utils.phase_scramble_3D(X_trans)
            X_trials , _ = self.get_trials(X_shuffled, BOOTSTRAP, trial_len, given_start_points, BTfactor, overlap, SEED)
            corr_coe = self.cal_avg_corr_coe_trials(X_trials, avg=True)
            corr_coe_topK = np.concatenate((corr_coe_topK, np.expand_dims(corr_coe, axis=0)), axis=0)
        return corr_coe_topK

    def calculate_sig_corr(self, corr_trials, nb_fold=1):
        assert self.n_components*self.n_permu*nb_fold == corr_trials.shape[0]*corr_trials.shape[1]
        sig_idx = -int(self.n_permu*self.p_value*self.n_components*nb_fold)
        corr_trials = np.sort(abs(corr_trials), axis=None)
        return corr_trials[sig_idx]
    
    def calculate_sig_multi_comp(self, corr_trials, nb_fold=1, nb_components=2):
        corr_agg = np.sum(corr_trials[:,:nb_components], axis=1)
        corr_agg = np.sort(abs(corr_agg), axis=None)
        assert self.n_permu*nb_fold == corr_agg.shape[0]
        sig_idx = -int(self.n_permu*self.p_value*nb_fold)
        return corr_agg[sig_idx]

    def cross_val(self, X_test, W_train):
        n_components = self.n_components
        corr_test = self.cal_avg_corr_coe(X_test, W_train)
        if self.signifi_level:
            corr_permu = self.permutation_test(X_test, W_train)
        else:
            corr_permu = None
        if self.message:
            print('Average ISC of the top {} components: {}'.format(n_components, corr_test))
        return corr_test, corr_permu
    
    def cross_val_trials(self, X_test, W_train, BOOTSTRAP, trial_len, given_start_points=None, BTfactor=10, overlap=0.9):
        n_components = self.n_components
        T = X_test.shape[0]
        EEG_trials, start_points = self.get_trials(X_test, BOOTSTRAP, trial_len, given_start_points, BTfactor, overlap)
        corr_trials = self.cal_avg_corr_coe_trials(EEG_trials, W_train, avg=False)
        if self.signifi_level:
            corr_permu = self.permutation_test_trials(X_test, W_train, BOOTSTRAP, trial_len, given_start_points, BTfactor, overlap)
        else:
            corr_permu = None
        if self.message:
            print('Average ISC of the top {} components: {}'.format(n_components, np.average(corr_trials, axis=0)))
        return corr_trials, start_points, corr_permu
    
    # def get_enhanced_data(self, CORRCA=True):
    #     assert self.leave_out == 1, "This function only works for leave-one-pair-out cross-validation."
    #     train_list_folds, test_list_folds, nb_tasks = self.get_train_test_data()
    #     n_components = self.n_components
    #     nb_folds = self.nb_folds
    #     enhanced_list = []
    #     for idx in range(0, nb_folds):
    #         [EEG_train], [EEG_test] = train_list_folds[idx], test_list_folds[idx]
    #         W_train, _, _, _ = self.fit(EEG_train) if not CORRCA else self.fit_corrca(EEG_train)
    #         EEG_test_trans = self.get_transformed_data_4D(EEG_test, W_train)
    #         EEG_enhanced = np.mean(EEG_test_trans, axis=2)  # Average across subjects
    #         enhanced_list.append(EEG_enhanced)
    #     return enhanced_list

    # def forward_model(self):
    #     assert self.save_W_perfold, "Please set save_W_perfold=True when initializing the class."
    #     forward_model_list = []
    #     for EEG_test, W_train in zip(self.test_list, self.W_train_list):
    #         fm_tasks = []
    #         nb_tasks = EEG_test.shape[-1]
    #         for task in range(nb_tasks):
    #             EEG_trans = self.get_transformed_data(EEG_test[..., task], W_train)
    #             EEG_task = self.get_transformed_data(EEG_test[..., task], None)
    #             shared = np.mean(EEG_trans, axis=2)
    #             fm_redun = np.transpose(EEG_task, (1, 2, 0)) @ shared @ LA.inv(shared.T @ shared)
    #             fm_tasks.append(utils.F_organize(fm_redun, self.L, self.offset))
    #         F = np.stack(fm_tasks, axis=2)
    #         forward_model_list.append(F)
    #     return forward_model_list
