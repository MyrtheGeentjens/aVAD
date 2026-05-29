import pickle
import numpy as np
from utils import check_alignment, plot_fixation_results
import matplotlib.pyplot as plt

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

subj_ids= [5,6,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22]

#1 - Check alignment of EOG with gaze data

for subj in subj_ids: 
    check_alignment(21, video_ids, 4500)


#2 - Plot fixations 

results= []
for subj_id in subj_ids: 
    fig, gaze_fix_level =plot_fixation_results(subj_id, video_ids, eps=10, min_samples=5, nb_nearby_samples=3, figsize=(15, 10), subplot_shape=None, screen_res=(1920, 1080))  
    plt.show()
    results.append(gaze_fix_level)
    print("subj id:", subj_id)
    print("fixation level:", gaze_fix_level)



