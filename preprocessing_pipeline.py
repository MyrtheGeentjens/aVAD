import utils
import os
import pickle
import algo
import glob
import copy
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

####### ---input parameters--- #######

subjects = ['Pilot_1', 'Pilot_2', 'Pilot_3', 'Pilot_4', 'Pilot_5', 'Pilot_6', 'Pilot_7', 'Pilot_8', 'Main_9', 'Main_10', 'Main_11', 'Main_12', 'Main_13', 'Main_14', 'Main_15', 'Main_16', 'Main_17', 'Main_18', 'Main_19', 'Main_20', 'Main_21', 'Main_22', 'Main_23'] #list of subjects to be included in the analysis (if any subject is not included, the data will not be preprocessed and saved for that subject)
bads_all = [[], ['P2', 'PO4'], ['CP6','P2', 'P7', 'P10', 'P8'], ['Iz'], ['P2'], ['P2', 'T8'], ['TP8', 'P2', 'P4'], ['P2','POz', 'P4', 'O1'], [], ['FC5', 'C5', 'O2', 'PO4', 'PO7', 'P2', 'P4', 'P6'], ['P2','PO4', 'O2'], [], ['AF7'], ['Pz','P2', 'POz', 'P4', 'T8'], ['PO4', 'P2', 'P4', 'CP2'], ['TP8'], [], ['P2', 'PO4', 'POz', 'O2', 'Oz', 'Iz', 'TP8'], [], [], [], ['CP2'], ['POz', 'P2', 'PO4']]                            #list of bad channels for each subject (if any)
fsStim = 30                                                #fps of the experiment video. EEG will be resampled to this frequency (for proper alignment of the 2 modalities)
feats_path_folder = "features"                             #folder where the extracted features are saved                          

# REMARK: the folder where the raw EEG is stored is defined in the utils.org_data_all_subjs function


####### ---preprocessing pipeline--- #######

#check if the data folder exists, if not create it (where the preprocessed data will be saved)
if not os.path.exists('data'):                             
    os.makedirs('data')

#collect and preprocess the data for all subjects
utils.org_data_all_subjs(subjects, bads_all, fsStim, feats_path_folder, ALLNEW= False)



