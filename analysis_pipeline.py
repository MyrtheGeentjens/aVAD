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
import aVAD_functions
from collections import defaultdict
import scipy.stats as stats
from create_folds import build_folds
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
# from pymer4.models import Lmer
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm


#### ### ---input parameters--- #######

fsStim = 30
segment_len = 60  # in seconds
# subj_ids=[21]
subj_ids= [5,6,8,10,12,13,14,15,18,19,20,21, 22,23]
# subj_ids = [ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23] #note: normaal gezien de echte (want er wordt min 1 gedaan om rekening te houden met de list indexering)
CCA_component= 3 # options: 1: first component; 2: second component; 3: sum of first 2 components; 4: biggest component of the first 3; 5: sum of 2 biggest components. 

video_ids = [
    "video06_T1a_1",
    "video07_T1a_2",
    "video12_T1a_3",
    "video07_T3_1",
    "video06_T3_2",
    "video05_T3_3",
    "video14_T1b_1",
    "video04_T1b_2",
    "video16_T1b_3",
    "video05_T1b_4",
    "video16_T2_1",
    "video04_T2_2",
    "video14_T4_1",
    "video12_T4_2",
    "video06_T5_1",
    "video04_T5_2"
]

crop_dict = {
    "04": [20,10],
    "05": [50, 0],
    "06": [20,10],
    "07": [0,28],
    "12" : [50, 50],
    "14": [0,10],
    "16": [0,40]
}

train_test_plan = {
    "video06_T1a_1": {"train": [(0,270)], "test": []},  # 270s totaal
    "video07_T1a_2": {"train": [(0,268)], "test": []},  # 268s totaal
    "video12_T1a_3": {"train": [(0, 280)], "test": []},  # 280s totaal
    "video14_T1b_1": {"train": [(0,250)], "test": []},  # 250s totaal
    "video04_T1b_2": {"train": [(0,270)], "test": []},  # 270s totaal
    "video16_T1b_3": {"train": [(0,280)], "test": []},  # 280s totaal
    "video05_T1b_4": {"train": [(0,170)], "test": []},  # 170s totaal
    
    "video16_T2_1": {"train": [], "test": [(0,280)]},  # 280s totaal
    "video04_T2_2": {"train": [], "test": [(0,270)]},  # 270s totaal
    "video07_T3_1": {"train": [], "test": [(0, 268)]},  # 268s totaal
    "video06_T3_2": {"train": [], "test": [(0,270)]},  # 270s totaal
    "video05_T3_3": {"train": [], "test": [(0,170)]},  # 170s totaal
    "video14_T4_1": {"train": [], "test": [(0,250)]},  # 250s totaal
    "video12_T4_2": {"train": [], "test": [(0, 280)]},  # 280s totaal
}

train_test_plan_2 = {
    "video06_T1a_1": {"train": [(80,200)], "test": [(0,80), (200,270)]},  # 270s totaal
    "video07_T1a_2": {"train": [(120, 268)], "test": [(0,120)]},  # 268s totaal
    "video12_T1a_3": {"train": [(0, 280)], "test": []},  # 280s totaal
    "video14_T1b_1": {"train": [(0,120)], "test": [(120,250)]},  # 250s totaal
    "video04_T1b_2": {"train": [(80,200)], "test": [(0,80), (200,270)]},  # 270s totaal
    "video16_T1b_3": {"train": [(180,280)], "test": [(0,180)]},  # 280s totaal
    "video05_T1b_4": {"train": [(50,110)], "test": [(0,50), (110,170)]},  # 170s totaal
    
    "video16_T2_1": {"train": [(0,180)], "test": [(180, 280)]},  # 280s totaal
    "video04_T2_2": {"train": [(0,80), (200,270)], "test": [(80,200)]},  # 270s totaal
    "video07_T3_1": {"train": [(0,120)], "test": [(120, 268)]},  # 268s totaal
    "video06_T3_2": {"train": [(0,80), (200,270)], "test": [(80,200)]},  # 270s totaal
    "video05_T3_3": {"train": [(0,50), (110,170)], "test": [(50,110)]},  # 170s totaal
    "video14_T4_1": {"train": [(120,250)], "test": [(0,120)]},  # 250s totaal
    "video12_T4_2": {"train": [], "test": [(0, 280)]},  # 280s totaal
}

train_test_plan_3 = {
    "video06_T1a_1": {"train": [(0,240)], "test": [(240,270)]},  # 270s totaal
    "video07_T1a_2": {"train": [(0,120)], "test": [(120,268)]},  # 268s totaal
    "video12_T1a_3": {"train": [(60,120)], "test": [(0,60), (120, 280)]},  # 280s totaal
    "video14_T1b_1": {"train": [(120,240)], "test": [(0,120), (240,250)]},  # 250s totaal
    "video04_T1b_2": {"train": [(180,240)], "test": [(0, 180), (240, 270)]},  # 270s totaal
    "video16_T1b_3": {"train": [(0,120)], "test": [(120,280)]},  # 280s totaal
    "video05_T1b_4": {"train": [(0,120)], "test": [(120,170)]},  # 170s totaal
    
    "video16_T2_1": {"train": [(0,120)], "test": [(120,280)]},  # 280s totaal
    "video04_T2_2": {"train": [(180,240)], "test": [(0,180), (240,270)]},  # 270s totaal
    "video07_T3_1": {"train": [(0,120)], "test": [(120, 268)]},  # 268s totaal
    "video06_T3_2": {"train": [(0,240)], "test": [(240,270)]},  # 270s totaal
    "video05_T3_3": {"train": [(0, 120)], "test": [(120,170)]},  # 170s totaal
    "video14_T4_1": {"train": [(120,240)], "test": [(0,120), (240,250)]},  # 250s totaal
    "video12_T4_2": {"train": [(60,120)], "test": [(0, 60), (120, 280)]},  # 280s totaal
}

train_test_plan_1b = {
    "video06_T1a_1": {"train": [(0,60),(60,120),(120,180), (180,240), (240,270)], "test": []},  # 270s totaal
    "video07_T1a_2": {"train": [(0,60),(60,120),(120,180), (180,240), (240,268)], "test": []},  # 268s totaal
    "video12_T1a_3": {"train": [(0,60),(60,120),(120,180), (180,240), (240,280)], "test": []},  # 280s totaal
    "video14_T1b_1": {"train": [(0,60),(60,120),(120,180), (180,240), (240,250)], "test": []},  # 250s totaal
    "video04_T1b_2": {"train": [(0,60),(60,120),(120,180), (180,240), (240,270)], "test": []},  # 270s totaal
    "video16_T1b_3": {"train": [(0,60),(60,120),(120,180), (180,240), (240,280)], "test": []},  # 280s totaal
    "video05_T1b_4": {"train": [(0,60),(60,120),(120,170)], "test": []},  # 170s totaal
    
    "video16_T2_1": {"train": [(0,80),(140,280)], "test": [(80,140)]},  # 280s totaal
    "video04_T2_2": {"train": [(0,80),(200,270)], "test": [(80,200)]},  # 270s totaal
    "video07_T3_1": {"train": [(0,60), (60,120),(180,240), (240,268)], "test": [(120, 180)]},  # 268s totaal
    "video06_T3_2": {"train": [(0,80),(200,270)], "test": [(80,200)]},  # 270s totaal
    "video05_T3_3": {"train": [(0,50),(110,170)], "test": [(50,110)]},  # 170s totaal
    "video14_T4_1": {"train": [(0,60), (120,180), (180,250)], "test": [(60,120)]},  # 250s totaal
    "video12_T4_2": {"train": [(0,50),(110,170), (230,280)], "test": [(50, 110),(170,230)]},  # 280s totaal
    
}
#telkens 1 attentive/distracted segment dubbel
train_test_plan_5 = {
    "video06_T1a_1": {"train": [(0,80),(140,270)], "test": [(80,140)]},  # 270s totaal
    "video07_T1a_2": {"train": [(0,120),(180,268)], "test": [(120,180)]},  # 268s totaal
    "video12_T1a_3": {"train": [(0,50),(110, 280)], "test": [(50,110)]},  # 280s totaal
    "video14_T1b_1": {"train": [(0,60),(120,250)], "test": [(60,120)]},  # 250s totaal
    "video04_T1b_2": {"train": [(0,140), (200,270)], "test": [(140,200)]},  # 270s totaal
    "video16_T1b_3": {"train": [(0,180), (240,280)], "test": [(180,240)]},  # 280s totaal
    "video05_T1b_4": {"train": [(0,50),(110,170)], "test": [(50,110)]},  # 170s totaal
    
    "video16_T2_1": {"train": [(0,60)], "test": [(180,240)]},  # 280s totaal
    "video04_T2_2": {"train": [(0,60)], "test": [(140,200)]},  # 270s totaal
    "video07_T3_1": {"train": [(0,60)], "test": [(120,180)]},  # 268s totaal
    "video06_T3_2": {"train": [(0,60)], "test": [(80,140)]},  # 270s totaal
    "video05_T3_3": {"train": [(110,170)], "test": [(50,110)]},  # 170s totaal
    "video14_T4_1": {"train": [(120,180)], "test": [(60,120)]},  # 250s totaal
    "video12_T4_2": {"train": [(220,280)], "test": [(50,110)]},  # 280s totaal
}



train_test_plan_5a_pod = {
    "video06_T1a_1": {"train": [(0,80),(140,270)], "test": []},  # 270s totaal
    "video07_T1a_2": {"train": [(0,120),(180,268)], "test": []},  # 268s totaal
    "video12_T1a_3": {"train": [(0,50),(110, 280)], "test": []},  # 280s totaal
    "video14_T1b_1": {"train": [(0,60),(120,250)], "test": []},  # 250s totaal
    "video04_T1b_2": {"train": [(0,140), (200,270)], "test": []},  # 270s totaal
    "video16_T1b_3": {"train": [(0,180), (240,280)], "test": []},  # 280s totaal
    "video05_T1b_4": {"train": [(0,50),(110,170)], "test": []},  # 170s totaal
    
    "video16_T2_1": {"train": [(60,120)], "test": []},  # 280s totaal
    "video04_T2_2": {"train": [(0,60)], "test": []},  # 270s totaal
    "video07_T3_1": {"train": [(180,240)], "test": []},  # 268s totaal
    "video06_T3_2": {"train": [(0,60)], "test": []},  # 270s totaal
    "video05_T3_3": {"train": [(110,170)], "test": []},  # 170s totaal
    "video14_T4_1": {"train": [(120,180)], "test": []},  # 250s totaal
    "video12_T4_2": {"train": [(110,170)], "test": []},  # 280s totaal
    "video06_T5_1": {"train": [], "test": [(0,270)]},  # 270s totaal
    "video04_T5_2": {"train": [], "test": [(0,270)]},  # 270s totaal
}

train_test_plan_5a = {
    "video06_T1a_1": {"train": [(0,80),(140,270)], "test": [(80,140)]},  # 270s totaal
    "video07_T1a_2": {"train": [(0,120),(180,268)], "test": [(120,180)]},  # 268s totaal
    "video12_T1a_3": {"train": [(0,50),(110, 280)], "test": [(50,110)]},  # 280s totaal
    "video14_T1b_1": {"train": [(0,60),(120,250)], "test": [(60,120)]},  # 250s totaal
    "video04_T1b_2": {"train": [(0,140), (200,270)], "test": [(140,200)]},  # 270s totaal
    "video16_T1b_3": {"train": [(0,180), (240,280)], "test": [(180,240)]},  # 280s totaal
    "video05_T1b_4": {"train": [(0,50),(110,170)], "test": [(50,110)]},  # 170s totaal
    
    "video16_T2_1": {"train": [(60,120)], "test": [(0,60),(120,280)]},  # 280s totaal
    "video04_T2_2": {"train": [(0,60)], "test": [(60,270)]},  # 270s totaal
    "video07_T3_1": {"train": [(180,240)], "test": [(0,180),(240,268)]},  # 268s totaal
    "video06_T3_2": {"train": [(0,60)], "test": [(60,270)]},  # 270s totaal
    "video05_T3_3": {"train": [(110,170)], "test": [(0,110)]},  # 170s totaal
    "video14_T4_1": {"train": [(120,180)], "test": [(0,120), (180,250)]},  # 250s totaal
    "video12_T4_2": {"train": [(110,170)], "test": [(0,110), (170,280)]},  # 280s totaal
}

train_test_plan_5a_pod2 = {
    "video06_T1a_1": {"train": [(0,80),(140,270)], "test": [(80,140)]},  # 270s totaal
    "video07_T1a_2": {"train": [(0,120),(180,268)], "test": [(120,180)]},  # 268s totaal
    "video12_T1a_3": {"train": [(0,50),(110, 280)], "test": [(50,110)]},  # 280s totaal
    "video14_T1b_1": {"train": [(0,60),(120,250)], "test": [(60,120)]},  # 250s totaal
    "video04_T1b_2": {"train": [(0,140), (200,270)], "test": [(140,200)]},  # 270s totaal
    "video16_T1b_3": {"train": [(0,180), (240,280)], "test": [(180,240)]},  # 280s totaal
    "video05_T1b_4": {"train": [(0,50),(110,170)], "test": [(50,110)]},  # 170s totaal
    
    "video16_T2_1": {"train": [(60,120)], "test": [(0,60),(120,180)]},  # 280s totaal
    "video04_T2_2": {"train": [(0,60)], "test": [(200,270)]},  # 270s totaal
    "video07_T3_1": {"train": [(180,240)], "test": [(0,120),(240,268)]},  # 268s totaal
    "video06_T3_2": {"train": [(0,60)], "test": [(200,270)]},  # 270s totaal
    "video05_T3_3": {"train": [(110,170)], "test": [(0,50)]},  # 170s totaal
    "video14_T4_1": {"train": [(120,180)], "test": [(0,60), (180,250)]},  # 250s totaal
    "video12_T4_2": {"train": [(110,170)], "test": [(0,50), (230,280)]},  # 280s totaal
    "video06_T5_1": {"train": [], "test": [(0,270)]},  # 270s totaal
    "video04_T5_2": {"train": [], "test": [(0,270)]},  # 270s totaal
}

train_test_plan_6 = {
    "video06_T1a_1": {"train": [(80,200)], "test": [(0,80),(200,270)]},  # 270s totaal
    "video07_T1a_2": {"train": [(120,180)], "test": [(0,120),(180,268)]},  # 268s totaal
    "video12_T1a_3": {"train": [(50,110), (170,230)], "test": [(0,50),(110,170),(230,280)]},  # 280s totaal
    "video14_T1b_1": {"train": [(60,120)], "test": [(0,60),(120,250)]},  # 250s totaal
    "video04_T1b_2": {"train": [(80,200)], "test": [(0,80),(200,270)]},  # 270s totaal
    "video16_T1b_3": {"train": [(180,240)], "test": [(0,180),(240,280)]},  # 280s totaal
    "video05_T1b_4": {"train": [(50,110)], "test": [(0,50), (110,170)]},  # 170s totaal
    
    "video16_T2_1": {"train": [(0,180),(240,280)], "test": [(180,240)]},  # 280s totaal
    "video04_T2_2": {"train": [(0,80),(200,270)], "test": [(80,200)]},  # 270s totaal
    "video07_T3_1": {"train": [(0,120),(180,268)], "test": [(120,180)]},  # 268s totaal
    "video06_T3_2": {"train": [(0,80),(200,270)], "test": [(80,200)]},  # 270s totaal
    "video05_T3_3": {"train": [(0,50), (110,170)], "test": [(50,110)]},  # 170s totaal
    "video14_T4_1": {"train": [(0,60),(120,250)], "test": [(60,120)]},  # 250s totaal
    "video12_T4_2": {"train": [(0,50),(110,170),(230,280)], "test": [(50,110), (170,230)]},  # 280s totaal

}

def compute_train_minutes(plan):
    total_seconds = 0

    for video, splits in plan.items():
        train_segments = splits["train"]

        for seg in train_segments:
            # handle both tuple (start, end) and list [start, end]
            if isinstance(seg, (list, tuple)) and len(seg) == 2:
                start, end = seg
                total_seconds += (end - start)
            else:
                raise ValueError(f"Invalid segment format in {video}: {seg}")

    return total_seconds /60

def compute_test_minutes(plan):
    total_seconds = 0

    for video, splits in plan.items():
        test_segments = splits["test"]

        for seg in test_segments:
            # handle both tuple (start, end) and list [start, end]
            if isinstance(seg, (list, tuple)) and len(seg) == 2:
                start, end = seg
                total_seconds += (end - start)
            else:
                raise ValueError(f"Invalid segment format in {video}: {seg}")

    return total_seconds /60

# print(compute_train_minutes(train_test_plan_5a_pod2))
# print(compute_test_minutes(train_test_plan_5a_pod2))

########  analysis pipeline  ########

#---analysis 1: mean values per subject (averaged over segments)---

def run_analysis_1():
    results=[]
    counter= 1
    n_subjects = len(subj_ids)

    for subj_id in subj_ids:
        print(f"\rProcessing subject {counter}/{n_subjects}...", end="")
        results_vector, _, _= aVAD_functions.analysis_1(video_ids, subj_id, fsStim, segment_len, train_test_plan_5a_pod2, CCA_component, crop_dict)
        results.append(results_vector)
        
        counter+=1
        

    #show results
    content= ["mean attentive", "std attentive", "mean distracted", "std distracted"]
    df = pd.DataFrame(results).T   
    df.index = content
    df.columns = [f"Subject {i+1}" for i in range(len(results))]
    print()
    print()
    print("Results of analysis 1: mean values per subject (correlations averaged over segments)")
    print()
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    df.to_excel("results.xlsx")
    print(df)

    attentive_mean= [x[0] for x in results]
    distracted_mean= [x[2] for x in results]

    u_stat, p_value = mannwhitneyu(attentive_mean, distracted_mean, alternative='greater')
    print(p_value)


    plt.boxplot([attentive_mean, distracted_mean], labels=['Attentive', 'Distracted'])
    plt.ylim([-0.02,0.14])
    plt.ylabel('Correlations of CC1')
    plt.title('CC1')
    plt.show()

    

#---analysis 1b: mean values per subject (averaged over segments) + cross-fold validation---
#ATTENTION: all the attentive data has to be in the train set

# def run_analysis_1b():
    
#     #create all folds
#     folds= build_folds(train_test_plan_1b, 5)
#     fold_results=[]
#     fold_counter= 1
    

#     for train_test_plan in folds: 
#         print("Processing fold ", fold_counter, "...")
#         results=[]
#         counter= 1
#         n_subjects = len(subj_ids)
        

#         for subj_id in subj_ids:
#             print(f"\rProcessing subject {counter}/{n_subjects}...", end="")
#             results_vector, _, _= aVAD_functions.analysis_1(video_ids, subj_id, fsStim, segment_len, train_test_plan_5a_pod2, CCA_component, crop_dict)
#             results.append(results_vector)
            
#             counter+=1
        
#         fold_results.append(results)
#         fold_counter +=1

#     #take mean of the folds
#     fold_results_arr=np.array(fold_results)
#     results= np.mean(fold_results_arr, axis=0)

#     #show results
#     content= ["mean attentive", "std attentive", "mean distracted", "std distracted"]
#     df = pd.DataFrame(results).T   
#     df.index = content
#     df.columns = [f"Subject {i+1}" for i in range(len(results))]
#     print()
#     print()
#     print("Results of analysis 1: mean values per subject (correlations averaged over segments)")
#     print()
#     pd.set_option('display.max_rows', None)
#     pd.set_option('display.max_columns', None)
#     df.to_excel("results.xlsx")
#     print(df)

# def run_analysis_1c():
    
#     #create all folds
       

#     n_subjects = len(subj_ids)
       
#     counter= 1
          
#     for subj_id in subj_ids:
#         print(f"\rProcessing subject {counter}/{n_subjects}...", end="")
        
        
#         CCA_components_segments, labels_segments, video_nB_per_segment= aVAD_functions.analysis_1Q(video_ids, subj_id, fsStim, segment_len, train_test_plan_5a_pod, CCA_component, crop_dict)
        
#         print(CCA_components_segments)
#         aVAD_functions.boxplot_analysis_1(CCA_components_segments, labels_segments, video_nB_per_segment)

#         counter+=1

def run_analysis_1d():
           

    n_subjects = len(subj_ids)
       
    counter= 1
          
    for subj_id in subj_ids:
        print(f"\rProcessing subject {counter}/{n_subjects}...", end="")
        
        
        CCA_components_segments_trial_5, labels_segments_tr5, video_nB_per_segment_tr5= aVAD_functions.analysis_1Q(video_ids, subj_id, fsStim, segment_len, train_test_plan_5a_pod, CCA_component, crop_dict)
        print(CCA_components_segments_trial_5, video_nB_per_segment_tr5)
        CCA_components_segments, labels_segments, video_nB_per_segment= aVAD_functions.analysis_1Q(video_ids, subj_id, fsStim, segment_len, train_test_plan_5a, CCA_component, crop_dict)
        
        print(CCA_components_segments)
        aVAD_functions.boxplot_analysis_1_with_trial5(CCA_components_segments, labels_segments, video_nB_per_segment, CCA_components_segments_trial_5, video_nB_per_segment_tr5)

        counter+=1
        
        
# def run_analysis_1e():
    
    

#     n_subjects = len(subj_ids)
       
#     counter= 1

#     all_CCA=[]
          
#     for subj_id in subj_ids:
#         print(f"\rProcessing subject {counter}/{n_subjects}...", end="")
        
        
#         CCA_components_segments, labels_segments, video_nB_per_segment= aVAD_functions.analysis_1Q(video_ids, subj_id, fsStim, segment_len, train_test_plan_5a_pod, CCA_component, crop_dict)
        
#         all_CCA.append(CCA_components_segments)
        
#         counter+=1

#     values= np.concatenate(all_CCA)
    

#     x = np.arange(len(values))  # 0 t/m 113

#     plt.figure(figsize=(10, 4))
#     plt.scatter(x, values, s=20)

#     plt.xlabel("Index")
#     plt.ylabel("Waarde")
#     plt.title("Scatter plot van 114 waarden")
#     plt.grid(True)

#     plt.show()
        

   

    


   

#---analysis 2: mean values per segment (correlations averaged over subjects)---
def run_analysis_2():
    results, labels_test = aVAD_functions.analysis_2(video_ids, fsStim, subj_ids, segment_len, train_test_plan, crop_dict, CCA_component)
    
    #display results
    results.append(labels_test)
   

    content = ["mean all subjects", "std all subjects", "labels"]
    df = pd.DataFrame(results).T
    df.columns = ["mean all subjects", "std all subjects", "labels"]
    df.index = [f"Segment {i+1}" for i in range(len(df))]

    print()
    print("Results of analysis 2: mean values per segment (correlations averaged over subjects)")
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    df.to_excel("results.xlsx")
    print(df)

    

   

#---analysis 3: compare identical segments distr vs att---

def run_analysis_3():
    counter= 1
    n_subjects = len(subj_ids)
    all_corr = defaultdict(lambda: {"attentive": [], "distracted": []})

    for subj_id in subj_ids:
        print(f"\rProcessing subject {counter}/{n_subjects}...", end="")
        print()
        result, corr_dict= aVAD_functions.analysis_3(video_ids, subj_id, fsStim, segment_len, train_test_plan_5a, crop_dict, CCA_component)
        print(result)

        #make dictionary for boxplots
        for video_nb, values in corr_dict.items():
            all_corr[video_nb]["attentive"].append(values["attentive"])
            all_corr[video_nb]["distracted"].append(values["distracted"])

        counter+=1
    print(all_corr)
    # t_stat, p_value = stats.ttest_rel(all_corr["07"]["distracted"], all_corr["07"]["attentive"],  alternative='less')
    pvals=[]
    video_nb=["04","05","06","07","12","14","16"]
    for nb in video_nb:
        t_stat_W, p_value_W= stats.wilcoxon(all_corr[nb]["distracted"], all_corr[nb]["attentive"], alternative='less')
        print("video_nb:", nb, "p value:", p_value_W)
        pvals.append(p_value_W)
    
    reject, pvals_corr, _, _ = multipletests(pvals, method='fdr_bh')
    print(reject)
    print(pvals_corr) 



    

    #boxplot vizualisation
    # aVAD_functions.boxplot_analysis_3("14", all_corr)
    # aVAD_functions.boxplot_analysis_3("06", all_corr)
    # aVAD_functions.boxplot_analysis_3("07", all_corr)
    # aVAD_functions.boxplot_analysis_3("16", all_corr)
    aVAD_functions.boxplot_analysis_3("12", all_corr)
    # aVAD_functions.boxplot_analysis_3("04", all_corr)
    # aVAD_functions.boxplot_analysis_3("05", all_corr)

#---analysis 4: p-value per subject ---
def run_analysis_4():
    results=[]
    p_vals=[]
    counter= 1
    n_subjects = len(subj_ids)

    for subj_id in subj_ids:
        print(f"\rProcessing subject {counter}/{n_subjects}...", end="")
        u_stat, p_value= aVAD_functions.analysis_4(video_ids, subj_id, fsStim, segment_len, train_test_plan_5a_pod2, CCA_component, crop_dict)
        results.append([u_stat, p_value])
        p_vals.append(p_value)


        
        counter+=1
    
    reject, pvals_corr, _, _ = multipletests(p_vals, method='fdr_bh') 
    print(reject)
    print(pvals_corr)

    #show results
    content= ["U-statistic", "p-value"]
    df = pd.DataFrame(results).T   
    df.index = content
    df.columns = [f"Subject {i}" for i in subj_ids]
    print()
    print("Results of analysis 4: p-value per subject")
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    df.to_excel("results.xlsx")
    print(df)




        

        
        
        

    



#---analysis 5: p-value over all subject ---
def run_analysis_5():
    results=[]
    
    u_stat, p_value = aVAD_functions.analysis_5(video_ids, fsStim, subj_ids, segment_len, train_test_plan, crop_dict, CCA_component)

    print()
    print("Results of analysis 5: p-value over all subjects")

    print("U-statistic:", u_stat)
    print("p-value", p_value)


#---analysis 6: look for the best class separation via fisher score ---
# def run_analysis_6():

    
#     score_per_type= aVAD_functions.analysis_6(video_ids, subj_ids, fsStim, segment_len, train_test_plan, crop_dict)

#     df = pd.DataFrame({
#     "Option": [
#         "CC1",
#         "CC2",
#         "CC1+CC2",
#         "Biggest CC of first 3 CCs",
#         "Sum of 2 biggest CCs"
#     ],
#     "Fisher Score": score_per_type})

#     print()
#     print(df)

#---analysis 7: look for the best class separation via LDA classifier and accuracy metric ---

# def run_analysis_7():

    
#     score_per_type= aVAD_functions.analysis_7(video_ids, subj_ids, fsStim, segment_len, train_test_plan, crop_dict)

#     df = pd.DataFrame({
#     "Option": [
#         "CC1",
#         "CC2",
#         "CC1+CC2",
#         "Biggest CC of first 3 CCs",
#         "Sum of 2 biggest CCs"
#     ],
#     "Accuracy": score_per_type})

#     print()
#     print(df)

#---analysis 8: check for significant correlations (by concatenating all test data) CCA---
def run_analysis_8():
    for subj_id in subj_ids:
        corr_sig_level = aVAD_functions.analysis_8(video_ids, subj_id, fsStim, segment_len, train_test_plan_5a, crop_dict)
        print("subj_id:" , subj_id, "sign_level:", corr_sig_level)

#---analysis 8: check for significant correlations (by concatenating all test data) CORRCA---
# def run_analysis_8a():
#     for subj_id in subj_ids:
#         corr_sig_level = aVAD_functions.analysis_8a(video_ids, subj_id, fsStim, segment_len, train_test_plan_5a, crop_dict)
#         print("subj_id:" , subj_id, "sign_level:", corr_sig_level)

def calculate_sig(res_trials, p_value=0.05):
    
    res_trials = np.sort(np.abs(res_trials).ravel())

    sig_idx = int((1 - p_value) * len(res_trials))

    return res_trials[sig_idx]      

#---analysis 9: Corr CCA (identical filter for all subjects)---
def run_analysis_9():
    result, ISC_segments, U_stat, p_value, labels, corr_coeffs =aVAD_functions.analysis_9(video_ids, subj_ids, fsStim, segment_len, train_test_plan_5a, CCA_component, crop_dict)
    
    result_att = ISC_segments[labels == 1]
    result_dis = ISC_segments[labels == 0]

    print(result_att)
    print(result_dis)
    print(p_value)
    print(ISC_segments)

    # corr_coeffs_att = corr_coeffs[labels == 1]
    # corr_coeffs_dis = corr_coeffs[labels == 0]

    # ISC1 = corr_coeffs_att[:, 0]
    # ISC2 = corr_coeffs_att[:, 1]
    # ISC3 = corr_coeffs_att[:, 2]
    # ISC4 = corr_coeffs_att[:, 3]
    # print(ISC4.shape)
    # ISC1_d = corr_coeffs_dis[:, 0]
    # ISC2_d = corr_coeffs_dis[:, 1]
    # ISC3_d = corr_coeffs_dis[:, 2]
    # ISC4_d = corr_coeffs_dis[:, 3]
    # print(ISC4_d.shape)
    
     
    # print(result)
    # print(ISC_segments)
    # print(U_stat, p_value) 

    # plt.figure(figsize=(10, 5))

    # data = [ISC1, ISC1_d, ISC2, ISC2_d, ISC3, ISC3_d, ISC4, ISC4_d]

    # box = plt.boxplot(
    #     data,
    #     positions=range(1, 9),
    #     patch_artist=True,
    #     showmeans=True
    # )

    # # kleuren
    # colors = ["lightblue", "lightcoral"] * 4
    # for patch, c in zip(box["boxes"], colors):
    #     patch.set_facecolor(c)

    # # ---- 1) onderste labels (A / D) ----
    # plt.xticks(
    #     range(1, 9),
    #     ["A", "D", "A", "D", "A", "D", "A", "D"],
    #     fontsize=12
    # )

    # # ---- 2) extra labels erboven (ISC1–ISC4) ----
    # for x, label in zip([1.5, 3.5, 5.5, 7.5], ["ISC1", "ISC2", "ISC3", "ISC4"]):
    #     plt.text(x, -0.002, label, ha="center", fontsize=13)

    # plt.ylabel("ISC", fontsize=15)

    # plt.tight_layout()
    # plt.show()

    
    

    

     

    # Time axis for segments
    time_segments = np.arange(25) * 60 + 30

    # Scale labels
    labels = 0.1 * labels

    # Expand labels to per-second resolution
    labels_per_second = np.repeat(labels, 60)

    # Per-second time axis
    time_seconds = np.arange(len(labels_per_second))

    fig, ax1 = plt.subplots(figsize=(12,5))

    ax1.plot(time_segments, ISC_segments, label='ISC_segments')
    ax1.scatter(time_segments, ISC_segments)

    ax1.axhline(y=ISC_segments[0], color='green', linestyle='--', label='Lowest attentive ISC')
    ax1.axhline(y=ISC_segments[17], color='red', linestyle='--', label='Highest distracted ISC')

    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('ISC')
    ax1.set_ylim([-0.01, 0.11])

    ax2 = ax1.twinx()

    ax2.plot(
        time_seconds,
        labels_per_second,
        color='black',
        alpha=0.6,
        label='labels'
    )

    ax2.set_ylim([-0.01, 0.11])
    ax2.set_yticks([0, 0.1])
    ax2.set_yticklabels(['Distracted', 'Attentive'])
    ax2.set_ylabel('Attention State')

    # Combine legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc='upper left',
        bbox_to_anchor=(1.02, 0.88)
    )

    plt.tight_layout()
    plt.subplots_adjust(right=0.75)

    plt.grid(True)
    plt.show()

#the significance level computation
def run_analysis_9a():
    perm_result =aVAD_functions.analysis_9a(video_ids, subj_ids, fsStim, segment_len, train_test_plan_5a_pod2, CCA_component, crop_dict)
    
    sig_level= calculate_sig(perm_result, p_value=0.05)
    print(sig_level)
    
    

#---analysis 10: generlaised CCA (one filter per subject)---
# def run_analysis_10():
#     result, ISC_segments= aVAD_functions.analysis_10(video_ids, subj_ids, fsStim, segment_len, train_test_plan_5a_pod2, CCA_component, crop_dict)
#     print(result) 
#     print(ISC_segments) 

#---analysis 11: MM -task---
def run_analysis_11():
    attentive_MM=[]
    distracted_MM=[]
    sig_level=[]

    for subj_id in subj_ids:
        att_acc_level, dis_acc_level, sig_att, sig_dis= aVAD_functions.analysis_11(video_ids, subj_id, fsStim, segment_len, train_test_plan_5a_pod2, crop_dict)
        print("subj_id:", subj_id)
        print("accuracy ATT:", att_acc_level, "with sig_level:", sig_att)
        print("accuracy DIS:", dis_acc_level, "with sig_level:", sig_dis)
        attentive_MM.append(att_acc_level)
        distracted_MM.append(dis_acc_level)
        sig_level.append(sig_att)
    
    print(attentive_MM)
    print(distracted_MM)
    print(sig_level)
    # Boxplot maken
    plt.figure(figsize=(6, 5))

    plt.boxplot(
        [attentive_MM, distracted_MM],
        labels=["Attentive", "Distracted"],
        showmeans=True
    )

    plt.ylabel("M-M accuracy", fontsize=15)
    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)

    # plt.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()
        

#---analysis 12: LMM ---
def run_analysis_12():
    

    #construct pandas table: segment_idx, category, correlation, participant video. 
    segment_idx_all=[]
    labels_all=[]
    participant_all=[]
    correlation_all=[]
    video_nb_all=[]

    
    

    counter=1
    for subj_id in subj_ids:
        print("Processing subject", subj_id, "...")
        segment_idx, labels, participant, correlation, video_nb= aVAD_functions.analysis_12(video_ids, subj_id, fsStim, segment_len, train_test_plan_5a_pod2, CCA_component, crop_dict)
        segment_idx_all.append(segment_idx)
        labels_all.append(labels)
        participant_all.append(participant)
        correlation_all.append(correlation)
        video_nb_all.append(video_nb)
        print(segment_idx.shape, correlation.shape, labels.shape)

        counter+=1
    
    segment_idx_all= np.concatenate(segment_idx_all)
    labels_all=np.concatenate(labels_all)
    participant_all=np.concatenate(participant_all)
    correlation_all=np.concatenate(correlation_all)
    video_nb_all=np.concatenate(video_nb_all)
    
    
    df = pd.DataFrame({
    "segment_idx": segment_idx_all.flatten(),
    "labels": labels_all.flatten(),
    "participant": participant_all.flatten(),
    "correlation": correlation_all.flatten(),
    "video_nb": video_nb_all.flatten()
    })
    
    df['z_correlation'] = np.arctanh(df['correlation'])
    print(df)
    df.to_excel("results.xlsx")

    model = smf.mixedlm(
        "z_correlation ~ C(labels)",
        df,
        groups=df["segment_idx"],   
        re_formula="~1"             
    )

    result = model.fit()
    print(result.summary())

    # #mini dataframe per video
    # video_list = ["04", "05", "06", "07", "12", "14", "16"]

    
    # for vid in video_list:
    #     print(f"Processing video {vid} ...")
        
    #     df_vid = df[df["video_nb"] == vid].copy()

    #     model = smf.mixedlm(
    #         "correlation ~ C(labels)",
    #         df_vid,
    #         groups=df_vid["participant"],   # random intercept per subject
    #         re_formula="~1"
    #     )

    #     result = model.fit()
    #     print("video:", vid)
    #     print(result.summary())
    

   
#per subject
# def run_analysis_13():

#     #construct pandas table: segment_idx, category, correlation, participant video. 
        

#     counter=1
#     for subj_id in subj_ids:
#         print("Processing subject", subj_id, "...")
#         segment_idx, labels, participant, correlation, video_nb= aVAD_functions.analysis_12(video_ids, subj_id, fsStim, segment_len, train_test_plan, CCA_component, crop_dict)
        
#         counter+=1
    
    
    
#         df = pd.DataFrame({
#         "segment_idx": segment_idx.flatten(),
#         "labels": labels.flatten(),
#         "participant": participant.flatten(),
#         "correlation": correlation.flatten(),
#         "video_nb": video_nb.flatten()
#         })

#         print(df)


#         model = smf.mixedlm(
#         "correlation ~ C(labels)",
#         df,
#         groups=df["video_nb"],   # random effect 1
#         re_formula="~1"             # alleen intercept per participant
#     )

#         result = model.fit()
#         print(result.summary())