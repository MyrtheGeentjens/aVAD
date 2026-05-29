
import utils
import os
import pickle
import algo
import glob
import copy
import json
import math
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import mannwhitneyu
import seaborn as sns
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
import numpy as np
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from permutation_test import *
from matplotlib.lines import Line2D
from tqdm import tqdm

# from pymer4.models import Lmer


# PART 1: data preparation functions
#------------------------------------

def get_labels_video(video_id, video_samples, fsStim, subj_id):
   

    #------------------------TRIAL 5 ----------------------------------------
    if video_id[9] == "5":
        distractor_labels = [0] * video_samples   #completely distracted
        
        
    
    #------------------------TRIAL 1 ----------------------------------------
    elif video_id[9] == "1":
        distractor_labels = [1] * video_samples   #completely attentive
    
    #------------------------OTHERS----------------------------------------------
    else:
        
        distractor_labels = [1] * video_samples #make label list for the video, where 1 = distractor and 0 = no distractor

        with open("distractors.json", "r") as f:
            distractor_dict = json.load(f)
        
        #Isis (PILOT 1) had another dataset
        if subj_id == 1:
            distractor_dict["video07_T3_1"] = [[60, 120]]
        
        
        
        distractor_intervals= distractor_dict[video_id]
        

        for interval in distractor_intervals:
            start_sec, end_sec = interval
            start_sample = start_sec * fsStim
            end_sample = end_sec * fsStim
            distractor_labels[start_sample:end_sample] = [0] * int(end_sample - start_sample)
    
    
    return np.array(distractor_labels)

# def prepare_data_for_LMM():


# def create_LMM():

#     # 1. Load your data
#     # Expected columns: 'participant', 'video_id', 'correlation_r'
#     df = pd.read_csv("eeg_data.csv")

#     # 2. Pre-processing: Fisher Z-Transformation
#     # Correlations aren't normally distributed; this fix is required for the math to work.
#     df['correlation_z'] = np.arctanh(df['correlation_r'])

#     # 3. Define the Model
#     # 'correlation_z' is what we want to explain (Dependent Variable)
#     # '1' represents the global average (the intercept)
#     # '(1 | participant)' handles individual brain differences
#     # '(1 | video_id)' handles the fact that some videos are "coming back"
#     model = Lmer("correlation_z ~ 1 + (1 | participant) + (1 | video_id)", data=df)

#     # 4. Fit the model
#     # This performs the "statistical test"
#     results = model.fit()

#     # 5. Print results
#     print(results)


def load_eeg_data_and_features(video_id, subj_id, fsStim):
    
    data_multimod_dict, features, original_length_samples = utils.prepare_data_subj(subj_id, video_id, fsStim)
    
    eeg_data = data_multimod_dict['EEG-EOG']

    eeg_data=eeg_data[0]  #array (samples x channels)
    features=features[0]  #array (samples x 1)

    return eeg_data, features, original_length_samples 




def boxplot_by_label(labels, values):
    labels = np.array(labels).flatten()
    values = np.array(values).flatten()

    values_0 = values[labels == 0]
    values_1 = values[labels == 1]

    plt.boxplot([values_0, values_1], labels=["distracted", "attentive"])
    plt.ylabel("Values")
    plt.title("Boxplot by label")
    plt.show()

def U_test_statistic(corr_segments, labels_segments):

    #use labels to split the correlations in 2 categories (attentive/distracted)
    attentive_corr, distracted_corr = split_corr_based_on_labels(corr_segments, labels_segments)

    #compute the U-statistic
    u_stat, p_value = mannwhitneyu(attentive_corr, distracted_corr, alternative='greater')

    return u_stat, p_value

def split_corr_based_on_labels(corr_segments, labels_segments):
    attentive_corr=[]
    distracted_corr=[]

    for i in range(len(corr_segments)):
        if labels_segments[i] ==1:
            attentive_corr.append(corr_segments[i])
        else:
            distracted_corr.append(corr_segments[i])

    return attentive_corr, distracted_corr




def determine_segments_label(segments_list_labels, video_id, subj_id):
    labels_per_segment = []  

    for segment in segments_list_labels:
        if all(x == 0 for x in segment):
            labels_per_segment.append(0)
        elif all(x == 1 for x in segment):
            labels_per_segment.append(1)
        else:
            print(video_id, "for subject", subj_id, "contains a segment with mixed labels")
    
    return np.array(labels_per_segment)



def create_train_mask(metadata_df, train_plan):
    
    train_mask = np.zeros(len(metadata_df), dtype=bool) #creates a boolean array: [False, False, False, False, ...]--> False=test, True=train

    for idx, row in metadata_df.iterrows(): 
        video_id = row["video_id"]
        start_sec = row["start_sec"]
        end_sec = row["end_sec"]

        if video_id not in train_plan: 
            continue

        intervals = train_plan[video_id] #collect the parts of the videos that will be included in the trainset

        for interval in intervals:
            interval_start, interval_end = interval

            if start_sec >= interval_start and end_sec <= interval_end:
                train_mask[idx] = True
                break #if it already fits in the first interval it is unnecessary to check the others

    return train_mask


def split_segment_dataset_by_train_plan(eeg_segments, feature_segments, metadata_df, train_plan):
    
    #create train mask
    train_mask= create_train_mask(metadata_df, train_plan)
    

    #create test mask
    test_mask = ~train_mask

    #split in train and test data
    eeg_train = eeg_segments[train_mask]
    feature_train = feature_segments[train_mask]
    eeg_test = eeg_segments[test_mask]
    feature_test = feature_segments[test_mask]
    metadata_train = metadata_df.loc[train_mask].reset_index(drop=True) #to discard rows not included in train
    metadata_test = metadata_df.loc[test_mask].reset_index(drop=True) #to discard rows not included in test

    #group 
    train_set = [eeg_train, feature_train, metadata_train] #eeg: (segments x samples x channels), feature: (segments x samples x 1), labels: (segments x samples x 1)
    test_set= [eeg_test, feature_test, metadata_test]

    return train_set, test_set





def collect_train_data(train_test_plan, video_ids, subj_id, fsStim):
        
    eeg_train_list = []
    feature_train_list = []

  
    
    for video_id, parts in train_test_plan.items():
        
        #check wheter video contains a train part
        if not parts.get("train"):
            continue  
        
        #load data
        eeg_data, features, _ = load_eeg_data_and_features(video_id, subj_id, fsStim)

        #segment the train part
        for start_sec, end_sec in parts["train"]:
            
            start= start_sec*fsStim
            end= end_sec*fsStim
            
            eeg_data_train= eeg_data[start:end]
            features_train= features[start:end]

            eeg_train_list.append(eeg_data_train)
            feature_train_list.append(features_train)
  

    #stacks all the arrays along the vertical axis, creating one big continuous array. 
    eeg_train = np.concatenate(eeg_train_list, axis=0)
    feature_train = np.concatenate(feature_train_list, axis=0) 

    train_set= [eeg_train, feature_train]

    return train_set



def collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict):

    
    eeg_test_list = []
    feature_test_list = []
    labels_test_list = []

    meta_data=[]

    
    for video_id, parts in train_test_plan.items():
        
        #check wheter video contains a test part
        if not parts.get("test"):
            continue  
        
        #load data
        eeg_data, features, tot_samples = load_eeg_data_and_features(video_id, subj_id, fsStim)
        labels_not_cropped= get_labels_video(video_id, tot_samples, fsStim, subj_id)
        
        #segment the test part
        for start_sec, end_sec in parts["test"]:

            vid_nb= video_id[5:7]

            crop_start, _ = crop_dict[vid_nb]
                       
            # Compute at which second the first segment starts
            seg_idx = math.ceil((start_sec - crop_start) / segment_len)
            seg_idx = max(seg_idx, 0)

            
            while True:
                seg_start = crop_start + seg_idx * segment_len
                seg_end = seg_start + segment_len
                

                seg_start_sample= seg_start*fsStim
                seg_end_sample= seg_end*fsStim

                if seg_end > tot_samples:
                    break

                # Only keep segments fully inside the test range
                if seg_end <= end_sec:
                    
                    eeg_data_segment = eeg_data[seg_start_sample: seg_end_sample]
                    feature_segment = features[seg_start_sample: seg_end_sample]
                    labels_segment= labels_not_cropped[seg_start_sample: seg_end_sample]
                    
                    eeg_test_list.append(eeg_data_segment)
                    feature_test_list.append(feature_segment)
                    labels_test_list.append(labels_segment)
                    meta_data.append([video_id, vid_nb, seg_start, seg_end])


                seg_idx += 1
    
    eeg_test= np.array(eeg_test_list)
    feature_test= np.array(feature_test_list)
    labels_test= determine_segments_label(labels_test_list, video_id, subj_id)
    meta_data=np.array(meta_data)
     
    test_set= [eeg_test, feature_test, labels_test]


    return test_set, meta_data


   


   
# PART 2: analysis helperfunctions
#------------------------------------


def results_analysis_3(correlations, labels, metadata):

    
    metadata_df = pd.DataFrame(metadata, columns=["video_id", "video_nb", "start_sec", "end_sec"])
    metadata_df["label"] = labels
    metadata_df["correlation"] = correlations
    

    # Only keep attentive segments and rename the correlation column.
    label_1_df = metadata_df[metadata_df["label"] == 1][
        ["video_id", "video_nb", "start_sec", "end_sec", "correlation"]
    ].rename(
        columns={
            "video_id": "video_id_attentive",
            "correlation": "correlation_attentive",
        }
    )

    # Only keep distracted segments and rename the correlation column.
    label_0_df = metadata_df[metadata_df["label"] == 0][
        ["video_id", "video_nb", "start_sec", "end_sec", "correlation"]
    ].rename(
        columns={
            "video_id": "video_id_distracted",
            "correlation": "correlation_distracted",
        }
    )

    # Keep rows that have the same video_nb, start_sec, and end_sec.
    result = pd.merge(
        label_1_df,
        label_0_df,
        on=["video_nb",  "start_sec", "end_sec"],
        how="inner",
    )

    result["higer corr attentive?"] = np.where(
        result["correlation_attentive"] > result["correlation_distracted"],
        "yes",
        "no",
    )

    result = result[
        [
            "video_id_attentive",
            "video_id_distracted",
            "video_nb",
            "start_sec",
            "end_sec",
            "correlation_attentive",
            "correlation_distracted",
            "higer corr attentive?",
        ]
    ]

    if result.empty:
        print("No matching segments found with both label 1 and label 0 for the same metadata.")
    else:
        print(result.to_string(index=False))

        corr_dict = {row["video_nb"]: {
        "attentive": row["correlation_attentive"],
        "distracted": row["correlation_distracted"],} for _, row in result.iterrows()}
    
    

    return result, corr_dict

def boxplot_analysis_1(correlations, labels, video_nB_per_segment):

    att_corr, dis_corr = split_corr_based_on_labels(correlations, labels)
    vid_att, vid_dis = split_corr_based_on_labels(video_nB_per_segment, labels)

    # FORCE CLEAN 1D
    att_corr = np.asarray(att_corr, dtype=float).ravel()
    dis_corr = np.asarray(dis_corr, dtype=float).ravel()

    fig, axes = plt.subplots(1, 2, figsize=(6, 6))

    titles = ['Attentive', 'Distracted']
    data = [att_corr, dis_corr]
    vids = [vid_att, vid_dis]

    all_values = np.concatenate([att_corr, dis_corr])
    y_min, y_max = np.min(all_values), np.max(all_values)
    margin = (y_max - y_min) * 0.1

    video_ids = ["04", "05", "06", "12", "14", "16", "07"]
    cmap = plt.cm.get_cmap('tab10', len(video_ids))
    color_map = {vid: cmap(i) for i, vid in enumerate(video_ids)}

    for ax_idx in range(len(axes)):
        ax = axes[ax_idx]
        values = data[ax_idx]
        vid_labels = vids[ax_idx]
        title = titles[ax_idx]

        ax.set_axisbelow(False)

        ax.boxplot(
            values,
            vert=True,
            patch_artist=True,
            widths=0.35,
            boxprops=dict(facecolor='lightgray', alpha=0.4, edgecolor='black'),
            medianprops=dict(color='red'),
            whiskerprops=dict(color='black'),
            capprops=dict(color='black')
        )

        for vid in video_ids:

            mask = (np.array(vid_labels) == vid)
            vid_values = np.array(values)[mask]

            if len(vid_values) == 0:
                continue

            x_jitter = np.random.normal(1, 0.08, size=len(vid_values))

            ax.scatter(
                x_jitter,
                vid_values,
                color=color_map[vid],
                alpha=0.9,
                s=70,
                edgecolor='black',
                linewidth=0.3,
                zorder=5
            )

        ax.set_title(title, fontsize=20)
        ax.set_ylabel(r'$\rho_{CC1}$' +" + "r'$\rho_{CC2}$', fontsize=20)
        ax.set_xticks([])
        ax.tick_params(axis='y', labelsize=17)
        ax.set_ylim(y_min - margin, y_max + margin)

    legend_elements = [
    Line2D(
        [0], [0],
        marker='o',
        color='w',
        label=f'Video {vid}',
        markerfacecolor=color_map[vid],
        markeredgecolor='black',
        markersize=8
    )
    for vid in video_ids
]

    fig.legend(
        handles=legend_elements,
        loc="upper center",
        ncol=4,
        frameon=False
    )
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    
    plt.show()


def boxplot_analysis_1_with_trial5(
    correlations,
    labels,
    video_nB_per_segment,
    corr_trial5,
    video_nb_trial5,
):

    att_corr, dis_corr = split_corr_based_on_labels(correlations, labels)
    vid_att, vid_dis = split_corr_based_on_labels(video_nB_per_segment, labels)

    podcast_corr = np.asarray(corr_trial5, dtype=float).ravel()
    podcast_vids = np.asarray(video_nb_trial5).astype(str).ravel()

    att_corr = np.asarray(att_corr, dtype=float).ravel()
    dis_corr = np.asarray(dis_corr, dtype=float).ravel()
    vid_att = np.asarray(vid_att).astype(str).ravel()
    vid_dis = np.asarray(vid_dis).astype(str).ravel()

    fig, axes = plt.subplots(1, 3, figsize=(9, 6))

    titles = ['Attentive', 'Math Task', 'Podcast']
    data = [att_corr, dis_corr, podcast_corr]
    vids = [vid_att, vid_dis, podcast_vids]

    all_values = np.concatenate([att_corr, dis_corr, podcast_corr])
    y_min, y_max = np.min(all_values), np.max(all_values)
    margin = (y_max - y_min) * 0.1 if y_max > y_min else 0.1

    video_ids = ["04", "05", "06", "12", "14", "16", "07"]
    cmap = plt.cm.get_cmap('tab10', max(len(video_ids), 1))
    color_map = {vid: cmap(i) for i, vid in enumerate(video_ids)}

    for ax_idx, (ax, values, vid_labels, title) in enumerate(zip(axes, data, vids, titles)):

        ax.set_axisbelow(False)

        ax.boxplot(
            values,
            vert=True,
            patch_artist=True,
            widths=0.3,
            boxprops=dict(facecolor='lightgray', alpha=0.4, edgecolor='black'),
            medianprops=dict(color='red'),
            whiskerprops=dict(color='black'),
            capprops=dict(color='black')
        )

        for vid in video_ids:
            mask = (np.array(vid_labels).astype(str) == vid)
            vid_values = np.array(values)[mask]

            if len(vid_values) == 0:
                continue

            x_jitter = np.random.normal(1, 0.08, size=len(vid_values))

            ax.scatter(
                x_jitter,
                vid_values,
                color=color_map[vid],
                alpha=0.9,
                s=70,
                edgecolor='black',
                linewidth=0.3,
                zorder=5
            )

        ax.set_title(title, fontsize=20)
        if ax_idx == 0:
            ax.set_ylabel(r'$\rho_{CC1}$' + " + " + r'$\rho_{CC2}$', fontsize=20)
        else:
            ax.set_ylabel("")
            ax.tick_params(axis='y', labelleft=False)
        ax.set_xticks([])
        ax.tick_params(axis='y', labelsize=17)
        ax.set_xlim(0.7, 1.3)
        ax.set_ylim(y_min - margin, y_max + margin)

    # legend_elements = [
    #     Line2D(
    #         [0], [0],
    #         marker='o',
    #         color='w',
    #         label=f'Video {vid}',
    #         markerfacecolor=color_map[vid],
    #         markeredgecolor='black',
    #         markersize=8
    #     )
    #     for vid in video_ids
    # ]

    # fig.legend(
    #     handles=legend_elements,
    #     loc="upper center",
    #     ncol=4,
    #     frameon=False
    # )
    plt.tight_layout(rect=[0, 0, 1, 0.9])

    plt.show()
    


def boxplot_analysis_3(video_nb, data_dict):
    # Check if the video ID exists in the dictionary
    if video_nb not in data_dict:
        print(f"Video ID '{video_nb}' not found.")
        return

    # Extract data for the specific video
    video_data = data_dict[video_nb]
    categories = ['attentive', 'distracted']

    titles = {
    'attentive': 'Attentive',
    'distracted': 'Distracted'
}
    
    # Define colors for participants: 1=green, 2=blue, 3=red, etc.
    # Replace your manual list with this line:

    participant_colors = plt.cm.get_cmap('tab20')(range(20)).tolist() + \
                     plt.cm.get_cmap('tab20b')(range(5)).tolist()
    
    # Create a figure with two side-by-side plots
    fig, axes = plt.subplots(1, 2, figsize=(6, 6))

    # 1. Find the min and max across all data points for this video
    all_values = video_data['attentive'] + video_data['distracted']
    y_min, y_max = min(all_values), max(all_values)
    margin = (y_max - y_min) * 0.1 # Adds 10% padding
    
    for i, category in enumerate(categories):
        values = video_data[category]
        ax = axes[i]

        
        
        
        # 1. Draw the boxplot
        # patch_artist=True allows us to fill the box with color
        ax.boxplot(values, vert=True, patch_artist=True,widths=0.6, 
                   boxprops=dict(facecolor='lightgray', alpha=0.3))
        
        # 2. Overlay individual participant values as colored dots
        for idx, val in enumerate(values):
            color = participant_colors[idx % len(participant_colors)]
            ax.scatter(1, val, color=color, label=f"Participant {idx + 1}", zorder=3, s=30)
            
        # Formatting the plot
        ax.set_title(titles[category], fontsize= 20)
        ax.set_ylabel(r'$\rho_{CC1}$' + " + " + r'$\rho_{CC2}$', fontsize=20)
        ax.tick_params(axis='y', labelsize=20)
        ax.set_xticks([])  # Hide the x-axis tick since there's only one box
        ax.set_ylim(-0.2, 0.4)
        # ax.legend()

    # plt.suptitle(f"Statistics for Video: {video_nb}", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    plt.show()

def LDA_classiefier(values, labels):

    # LDA model
    pipeline = Pipeline([
    ('sampler', RandomUnderSampler(sampling_strategy=1.0)),  # a/b= 1
    ('lda', LinearDiscriminantAnalysis())
])
    # 5-fold cross-validation (stratified = keeps class-ratio in every fold identical to original data)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # accuracies per fold
    scores = cross_val_score(pipeline, values, labels, cv=cv, scoring='accuracy')

    # resultaten samenvatten
    mean_acc = np.mean(scores)
    std_acc = np.std(scores)

    return mean_acc, std_acc



def fisher_score(correlations, labels):
    
    attentive, distracted = split_corr_based_on_labels(correlations, labels)

    mean_att, mean_dis = np.mean(attentive), np.mean(distracted)
    var_att, var_dis = np.var(attentive), np.var(distracted)

    fisher_score =(mean_att - mean_dis)**2 / (var_att + var_dis)

    return fisher_score
    

def calculate_separation_score(result_vector):
    
    m1= result_vector[0]
    s1= result_vector[1]
    m2= result_vector[2]
    s2= result_vector[3]

    # Prevent division by zero if STDs are 0
    if (s1 + s2) == 0:
        return 0
    return abs(m1 - m2) / (s1 + s2)


    


    


def results_analysis_1(corr_segments, labels_segments, fsStim= None, subj_id=None, segment_len=None):
    

    #use labels to split the correlations in 2 categories (attentive/distracted)
    attentive_corr, distracted_corr = split_corr_based_on_labels(corr_segments, labels_segments)

    print(len(attentive_corr), len(distracted_corr))
    
    mean_attentive = np.mean(attentive_corr)
    mean_distracted = np.mean(distracted_corr)
    
    std_attentive = np.std(attentive_corr)
    std_distracted = np.std(distracted_corr)

    #result vector
    result_vector= [mean_attentive, std_attentive, mean_distracted, std_distracted]
    
    return result_vector




def analysis_1_algo(train_set, test_set, fsStim, subj_id, segment_len, CCA_comp): 

    #extract data
    eeg_train= train_set[0]
    eeg_test= test_set[0]
    feature_train= train_set[1]
    feature_test=test_set[1]
    label_test=test_set[2]

    eeg_attentive_test=[]
    feat_attentive_test=[]

    #collect attentive test data
    # for i in range(len(label_test)):
    #     if label_test[i]== 0:
    #         feat_attentive_test.append(feature_test[i])
    #         eeg_attentive_test.append(eeg_test[i])
    

    #Train decoder
    
    cca = algo.CanonicalCorrelationAnalysis(fsStim, L_EEG=3, L_Stim=15, offset_EEG=1, offset_Stim=0)    
    _, V_eeg, V_stim, _ = cca.fit(eeg_train, feature_train) 
    # print(V_eeg.shape, V_stim.shape)
    
    #Test procedure
    corr_coeffs, _ = cca.cal_corr_coe_trials(eeg_test, feature_test, V_eeg, V_stim, avg=False) #corr_coeffs: segments x CCA components
    
    CC1= corr_coeffs[:, 0] 
    CC2= corr_coeffs[:, 1]
    CC12= CC1 + CC2

    #Max of the first 3
    CCA_max = np.max(corr_coeffs[:,:3], axis=1)
    

    # Rank 2 biggest sum
    top2_indices = np.argsort(corr_coeffs, axis=1)[:, -2:]
    top2_values = np.take_along_axis(corr_coeffs, top2_indices, axis=1)
    CCA_rank = top2_values.sum(axis=1)
    
    
    CCA_component = {1: CC1, 2: CC2, 3: CC12, 4: CCA_max, 5: CCA_rank, 6:corr_coeffs}[CCA_comp] #CCA_component: segments x 1
       
    return CCA_component

def analysis_10_algo(eeg_data_train_subj_stack, eeg_data_test_subj_stack, fsStim, subj_id, segment_len, CCA_component): 

    print("Training decoder...")

    #Train decoder
    gcca = algo.GeneralizedCCA(fsStim, L=5, offset=2)    
    W_stack, _, _, _ = gcca.fit(eeg_data_train_subj_stack)  #one filter per subject: (channels*lags) x subjs x components
    
    print(W_stack.shape)

    print("Processing test data...")

    print(len(eeg_data_test_subj_stack), eeg_data_test_subj_stack[0].shape)

    #Test procedure
    corr_coeffs = gcca.cal_avg_corr_coe_trials(eeg_data_test_subj_stack, W_stack, avg=False) #corr_coeffs: segments x CCA components
    
    
    print(corr_coeffs.shape)
    CC1= corr_coeffs[:, 0] 
    CC2= corr_coeffs[:, 1]
    CC12= CC1 + CC2

    #Max of the first 3
    CCA_max = np.max(corr_coeffs[:,:3], axis=1)
    

    # Rank 2 biggest sum
    top2_indices = np.argsort(corr_coeffs, axis=1)[:, -2:]
    top2_values = np.take_along_axis(corr_coeffs, top2_indices, axis=1)
    CCA_rank = top2_values.sum(axis=1)
    
    
    CCA_component = {1: CC1, 2: CC2, 3: CC12, 4: CCA_max, 5: CCA_rank}[CCA_component] #CCA_component: segments x 1
       
    return CCA_component

def analysis_9_algo(eeg_data_train_subj_stack, eeg_data_test_subj_stack, fsStim, subj_id, segment_len, CCA_component): 
    
    print("Training decoder...")
    #Train decoder
    gcca = algo.GeneralizedCCA(fsStim, L=5, offset=2)    
    W, _, _, _ = gcca.fit_corrca(eeg_data_train_subj_stack)  #one filter for all subjects: (channels*lags) x components
    print("W", W.shape)

    #create pseudo stack
    N= eeg_data_train_subj_stack.shape[2] #amount of subjects
    W_stack = np.repeat(W[:, None, :], N, axis=1)

        
    print("Processing test data...")
    #Test procedure
    corr_coeffs = gcca.cal_avg_corr_coe_trials(eeg_data_test_subj_stack, W_stack, avg=False) #corr_coeffs: segments x CCA components
    
    
    
    CC1= corr_coeffs[:, 0] 
    CC2= corr_coeffs[:, 1]
    CC12= CC1 + CC2

    
    #Max of the first 3
    CCA_max = np.max(corr_coeffs[:,:3], axis=1)
    

    # Rank 2 biggest sum
    top2_indices = np.argsort(corr_coeffs, axis=1)[:, -2:]
    top2_values = np.take_along_axis(corr_coeffs, top2_indices, axis=1)
    CCA_rank = top2_values.sum(axis=1)
    
    
    CCA_components = {1: CC1, 2: CC2, 3: CC12, 4: CCA_max, 5: CCA_rank}[CCA_component] #CCA_component: segments x 1
       
    return CCA_components, corr_coeffs
  

def analysis_9a_algo(eeg_data_train_subj_stack, eeg_data_test_subj_stack, fsStim, subj_id, segment_len, CCA_component): 
    
    print("Training decoder...")
    #Train decoder
    gcca = algo.GeneralizedCCA(fsStim, L=5, offset=2)    
    W, _, _, _ = gcca.fit_corrca(eeg_data_train_subj_stack)  #one filter for all subjects: (channels*lags) x components
    print("W", W.shape)

    #create pseudo stack
    N= eeg_data_train_subj_stack.shape[2] #amount of subjects
    W_stack = np.repeat(W[:, None, :], N, axis=1)

    n_permutations=200
    perm_results = np.zeros((n_permutations,5))

    for j in tqdm(range(n_permutations)):
        eeg_per_subj = [np.array(eeg_data_test_subj_stack)[..., i] for i in range(eeg_data_test_subj_stack[0].shape[2])]
        
        eeg_per_subj_shuffled = []
        for subject in (range(len(eeg_per_subj))):
            idx = np.random.permutation(len(eeg_per_subj[subject]))
            shuffled_eeg = np.array([eeg_per_subj[subject][i] for i in idx])
            eeg_per_subj_shuffled.append(shuffled_eeg)

        eeg_shuffled_stacked = np.stack(eeg_per_subj_shuffled, axis=-1)
        
        result=[]
        
        for i in range(eeg_shuffled_stacked.shape[0]):
            result.append(np.array(eeg_shuffled_stacked[i]))
        

        

        
        print("Processing test data...")
        #Test procedure
        # corr_coeffs = gcca.cal_avg_corr_coe_trials(eeg_data_test_subj_stack, W_stack, avg=False) #corr_coeffs: segments x CCA components
        corr_coeffs = gcca.cal_avg_corr_coe_trials(result, W_stack, avg=False) #corr_coeffs: segments x CCA components
        
        corr_coeffs_mean = np.mean(corr_coeffs, axis=0)
        perm_results[j] = corr_coeffs_mean


    return perm_results

def analysis_8a_algo(train_set, test_set, fsStim, subj_id, segment_len): 

    #extract data
    eeg_train= train_set[0]
    eeg_test= test_set[0]
    feature_train= train_set[1]
    feature_test=test_set[1]
    label_test=test_set[2]
    

    #Train decoder
    cca = algo.CanonicalCorrelationAnalysis(fsStim, L_EEG=3, L_Stim=15, offset_EEG=1, offset_Stim=0)    
    _, V_eeg, V_stim, _ = cca.fit(eeg_train, feature_train) 
    
    #Test procedure
    
    corr_coeffs, _ = cca.cal_corr_coe_trials(eeg_test, feature_test, V_eeg, V_stim, avg=False) #corr_coeffs: segments x CCA components
    

    attentive_corr_coeff= corr_coeffs[label_test == 1]
    mean_per_comp = np.mean(attentive_corr_coeff, axis=0, keepdims=True)

    return mean_per_comp

def analysis_8_algo(train_set, test_set, fsStim, segment_len): 

    #extract data
    eeg_train= train_set[0]
    eeg_test= test_set[0]
    feature_train= train_set[1]
    feature_test=test_set[1]
    label_test=test_set[2]

    feat_attentive_test= []
    eeg_attentive_test= []
    
    #collect attentive test data
    for i in range(len(label_test)):
        if label_test[i]== 1:
            feat_attentive_test.append(feature_test[i])
            eeg_attentive_test.append(eeg_test[i])

    
    #Train decoder
    cca = algo.CanonicalCorrelationAnalysis(fsStim, L_EEG=3, L_Stim=15, offset_EEG=1, offset_Stim=0)    
    _, V_eeg, V_stim, _ = cca.fit(eeg_train, feature_train) 

    #permutation test: concatenated data
    # _,_,_, acc_sig_level, corr_sig_level,_ = cca.cal_corr_compete_trials(test_eeg_concat, test_feat_concat, V_eeg, V_stim, True, segment_len, given_start_points=None, SEED=None, BTfactor=10, overlap=0.9, SIGLEVEL=True, nb_compete=1)
    
    #permutation test: data in segments
    # acc_sig_level , corr_sig_level, CC12_sig_level= cca.cal_corr_compete_own_segments(eeg_test, feature_test, V_eeg, V_stim, True)

    #only permutation (verander dat je wel de V_X en V_Y meegeeft)
    # acc_sig_level, corr_sig_level= cca.permutation_test_trials(eeg_test, feature_test, None, V_eeg, V_stim)

    #new
    corr_sig_level= permutation_test(eeg_attentive_test, feat_attentive_test, V_eeg, V_stim, 1000)

    
    

    return corr_sig_level

def analysis_8_algo2(train_set, test_set, fsStim, segment_len): 

    #extract data
    eeg_train= train_set[0]
    eeg_test= test_set[0]
    feature_train= train_set[1]
    feature_test=test_set[1]
    label_test=test_set[2]

    feat_attentive_test= []
    eeg_attentive_test= []
    
    #collect attentive test data
    for i in range(len(label_test)):
        if label_test[i]== 1:
            feat_attentive_test.append(feature_test[i])
            eeg_attentive_test.append(eeg_test[i])

    
    #Train decoder
    cca = algo.CanonicalCorrelationAnalysis(fsStim, L_EEG=3, L_Stim=15, offset_EEG=1, offset_Stim=0)    
    _, V_eeg, V_stim, _ = cca.fit(eeg_train, feature_train) 

    #permutation test: concatenated data
    # _,_,_, acc_sig_level, corr_sig_level,_ = cca.cal_corr_compete_trials(test_eeg_concat, test_feat_concat, V_eeg, V_stim, True, segment_len, given_start_points=None, SEED=None, BTfactor=10, overlap=0.9, SIGLEVEL=True, nb_compete=1)
    
    #permutation test: data in segments
    # acc_sig_level , corr_sig_level, CC12_sig_level= cca.cal_corr_compete_own_segments(eeg_test, feature_test, V_eeg, V_stim, True)

    #only permutation (verander dat je wel de V_X en V_Y meegeeft)
    # acc_sig_level, corr_sig_level= cca.permutation_test_trials(eeg_test, feature_test, None, V_eeg, V_stim)

    #new
    corr_sig_level= permutation_test_GCCA(eeg_attentive_test, feat_attentive_test, V_eeg, V_stim, 1000)

    
    

    return corr_sig_level

def analysis_11_algo(train_set, test_set, fsStim, segment_len): 

    #extract data
    eeg_train= train_set[0]
    eeg_test= test_set[0]
    feature_train= train_set[1]
    feature_test=test_set[1]
    label_test=test_set[2]

    eeg_att_list=[]
    eeg_dis_list=[]
    feat_att_list=[]
    feat_dis_list=[]

    for i in range(len(label_test)):
        label=label_test[i]
        eeg_segment=eeg_test[i]
        feat_segment=feature_test[i]

        if label == 1:
            eeg_att_list.append(eeg_segment)
            feat_att_list.append(feat_segment)
        
        if label == 0:
            eeg_dis_list.append(eeg_segment)
            feat_dis_list.append(feat_segment)
    
    eeg_att_concat= np.concatenate(eeg_att_list)
    eeg_dis_concat= np.concatenate(eeg_dis_list)
    feat_att_concat= np.concatenate(feat_att_list)
    feat_dis_concat= np.concatenate(feat_dis_list)

    # print(len(eeg_att_list))
    # print(len(eeg_dis_list))
    

    #Train decoder
    cca = algo.CanonicalCorrelationAnalysis(fsStim, L_EEG=3, L_Stim=15, offset_EEG=1, offset_Stim=0)    
    _, V_eeg, V_stim, _ = cca.fit(eeg_train, feature_train) 


    #MM attentive
    corr_match_att, corr_mm_att,_, sig_att, _,_ = cca.cal_corr_compete_trials_MM(eeg_att_concat, feat_att_concat, V_eeg, V_stim, True, segment_len, given_start_points=None, SEED=None, BTfactor=10, overlap=0.9, SIGLEVEL=True, nb_compete=1)
    acc_att, _, _ = utils.eval_mm_CC12(corr_match_att, corr_mm_att, message=False)
    
    #MM distracted 
    corr_match_dis,corr_mm_dis,_,sig_dis, _,_ = cca.cal_corr_compete_trials_MM(eeg_dis_concat, feat_dis_concat, V_eeg, V_stim, True, segment_len, given_start_points=None, SEED=None, BTfactor=10, overlap=0.9, SIGLEVEL=True, nb_compete=1)
    acc_dis, _, _ = utils.eval_mm_CC12(corr_match_dis, corr_mm_dis, message=False)

  

    return acc_att, acc_dis, sig_att, sig_dis

def analysis_11_algo2(train_set, test_set, fsStim, segment_len): 

    #extract data
    eeg_train= train_set[0]
    eeg_test= test_set[0]
    feature_train= train_set[1]
    feature_test=test_set[1]
    label_test=test_set[2]

    eeg_att_list=[]
    eeg_dis_list=[]
    feat_att_list=[]
    feat_dis_list=[]

    for i in range(len(label_test)):
        label=label_test[i]
        eeg_segment=eeg_test[i]
        feat_segment=feature_test[i]

        if label == 1:
            eeg_att_list.append(eeg_segment)
            feat_att_list.append(feat_segment)
        
        if label == 0:
            eeg_dis_list.append(eeg_segment)
            feat_dis_list.append(feat_segment)
    
    

    #Train decoder
    cca = algo.CanonicalCorrelationAnalysis(fsStim, L_EEG=3, L_Stim=15, offset_EEG=1, offset_Stim=0)    
    _, V_eeg, V_stim, _ = cca.fit(eeg_train, feature_train) 

    #MM attentive
    corr_match_att, corr_mm_att,_, _, _,_ = cca.cal_corr_compete_trials_MM2(eeg_att_list, feat_att_list, V_eeg, V_stim, SIGLEVEL=False, nb_compete=1)
    acc_att, _, sig_att = utils.eval_mm_CC12(corr_match_att, corr_mm_att, message=False)
    
    #MM distracted
    corr_match_dis,corr_mm_dis,_,_, _,_ = cca.cal_corr_compete_trials_MM2(eeg_dis_list, feat_dis_list, V_eeg, V_stim, SIGLEVEL=False, nb_compete=1)
    acc_dis, _, sig_dis = utils.eval_mm_CC12(corr_match_dis, corr_mm_dis, message=False)

  

    return acc_att, acc_dis, sig_att, sig_dis



def analysis_6_algo(video_ids, subj_ids, fsStim, segment_len, train_test_plan, CCA_component, crop_dict):

    values_list=[]
    labels_list=[]

    counter= 1
    n_subjects = len(subj_ids)
    
    for subj_id in subj_ids:
        print(f"\rProcessing subject {counter}/{n_subjects}...", end="")

        #Aquire train data
        train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

        #Aquire test data + its labels
        test_set, _= collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict) 
        labels=test_set[2]
        
        #algo
        correlations =analysis_1_algo(train_set, test_set, fsStim, subj_id, segment_len, CCA_component) #segments x 1

        values_list.extend(list(correlations))
        labels_list.extend(list(labels))

        counter+=1
        
        values_arr= np.array(values_list)
        labels_arr= np.array(labels_list)
                
    return values_arr, labels_arr


def analysis_2_algo(video_ids,subj_ids,fsStim,segment_len, train_test_plan, crop_dict, CCA_component):

    #get correlations (subjects x segments)
    CCA_in_list = []
    counter= 1
    n_subjects = len(subj_ids)

    for subj_id in subj_ids:
        print(f"\rProcessing subject {counter}/{n_subjects}...", end="")
        if subj_id==1:
            raise Exception("Subject 1 has different labels. This one cannot be included in analysis 2.")

        #Aquire train data
        train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

        #Aquire test data + its labels
        test_set, _= collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict) 

        correlations = analysis_1_algo(train_set, test_set, fsStim, subj_id, segment_len, CCA_component) #segments x 1
        CCA_in_list.append(correlations)
       
        counter+=1  

    CCA_in_matrix = np.stack(CCA_in_list) #subjects x segments
    
    return CCA_in_matrix

def results_analysis_2(CCA_in_matrix):

    # For every segment the mean and std of all subjects
    mean_per_segment = CCA_in_matrix.mean(axis=0) #segments x 1
    std_per_segment = CCA_in_matrix.std(axis=0) #segments x 1

    result_vector= [mean_per_segment, std_per_segment]

    return result_vector 

# PART 2: analysis mainfunctions
#------------------------------------

def analysis_1(video_ids, subj_id, fsStim, segment_len, train_test_plan, CCA_component, crop_dict):

    

    #Aquire train data
    train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

    #Aquire test data + its labels
    test_set, meta = collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict) 
    print(meta)
    
     
    #algo
    CCA_component =analysis_1_algo(train_set, test_set, fsStim, subj_id, segment_len, CCA_component) #segments x 1
    print(CCA_component)
    #compute results
    labels_test= test_set[2]
    result_vector= results_analysis_1(CCA_component, labels_test, fsStim, subj_id, segment_len)

    return result_vector, CCA_component, labels_test
    

def analysis_1Q(video_ids, subj_id, fsStim, segment_len, train_test_plan, CCA_component, crop_dict):

    

    #Aquire train data
    train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

    #Aquire test data + its labels
    test_set, meta_data= collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict) 
    video_nB_per_segment= meta_data[:,1]
    
     
    #algo
    CCA_component =analysis_1_algo(train_set, test_set, fsStim, subj_id, segment_len, CCA_component) #segments x 1

    #compute labels
    labels_test= test_set[2]
    
    return CCA_component, labels_test, video_nB_per_segment




def analysis_2(video_ids, fsStim, subj_ids, segment_len, train_test_plan, crop_dict, CCA_component):

       
    #Get test labels (subj 2-23)
    test_set, _= collect_test_data(train_test_plan, video_ids, subj_ids[1], fsStim, segment_len, crop_dict)  #labels are identical for all subj, (except subject 1!)
    labels_test= test_set[2]
    
    #algo
    CCA_in_matrix= analysis_2_algo(video_ids,subj_ids,fsStim,segment_len, train_test_plan, crop_dict, CCA_component) #subjects x segments

    #compute results
    result_vector= results_analysis_2(CCA_in_matrix)
    
    return result_vector, labels_test

def analysis_3(video_ids, subj_id, fsStim, segment_len, train_test_plan, crop_dict, CCA_component):

    #Aquire train data
    train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

    #Aquire test data + labels + metadata
    test_set, meta_data= collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict)
    labels_test= test_set[2]
    

    #algo
    CCA_component =analysis_1_algo(train_set, test_set, fsStim, subj_id, segment_len, CCA_component) #segments x 1

    #compute results
    result, corr_dict= results_analysis_3(CCA_component, labels_test, meta_data)

    return result, corr_dict

def analysis_4(video_ids, subj_id, fsStim, segment_len, train_test_plan, CCA_component, crop_dict):

    #Aquire train data
    train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

    #Aquire test data + its labels
    test_set, _= collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict)
    
    #algo
    labels_test= test_set[2]
    correlations =analysis_1_algo(train_set, test_set, fsStim, subj_id, segment_len, CCA_component)

    #Ustatistic
    u_stat, p_value= U_test_statistic(correlations, labels_test)

    return u_stat, p_value

def analysis_5(video_ids, fsStim, subj_ids, segment_len, train_test_plan, crop_dict, CCA_component):

    results, labels_test= analysis_2(video_ids, fsStim, subj_ids, segment_len, train_test_plan, crop_dict, CCA_component)

    mean_per_segment= results[0]

    #U-statistic
    u_stat, p_value= U_test_statistic(mean_per_segment, labels_test)
    return u_stat, p_value

def analysis_6(video_ids, subj_ids, fsStim, segment_len, train_test_plan, crop_dict):

    CCA_types= [1,2,3,4,5]
    score_per_type=[]

    counter= 1

    
    for type in CCA_types:
        
        print("processing CCA_type", counter)
        print()

        

        values, labels = analysis_6_algo(video_ids, subj_ids, fsStim, segment_len, train_test_plan, type, crop_dict)
        

        
        #score
        score=fisher_score(values, labels)
        score_per_type.append(score)

        counter+=1
        
    
    return score_per_type

def analysis_7(video_ids, subj_ids, fsStim, segment_len, train_test_plan, crop_dict):

    CCA_types= [1,2,3,4,5]
    score_per_type=[]

    counter= 1

    
    for type in CCA_types:
        print()
        print("processing CCA_type", counter)
        print()

        

        values, labels = analysis_6_algo(video_ids, subj_ids, fsStim, segment_len, train_test_plan, type, crop_dict)
        values = values.reshape(-1, 1)
        
        #score
        mean_acc, std_acc=LDA_classiefier(values, labels)
        score_per_type.append(mean_acc)

        counter+=1
        
    
    return score_per_type

def analysis_8(video_ids, subj_id, fsStim, segment_len, train_test_plan, crop_dict):

    #Aquire train data
    train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

    #Aquire test data + its labels
    test_set, _= collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict) 
        
    #algo
    corr_sig_level= analysis_8_algo(train_set, test_set, fsStim, segment_len)


    return corr_sig_level

def analysis_8a(video_ids, subj_id, fsStim, segment_len, train_test_plan, crop_dict):

    #Aquire train data
    train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

    #Aquire test data + its labels
    test_set, _= collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict) 
        
    #algo
    corr_sig_level= analysis_8_algo2(train_set, test_set, fsStim, segment_len)


    return corr_sig_level



    

# def analysis_8a(video_ids, subj_id, fsStim, segment_len, train_test_plan, crop_dict):

#     #Aquire train data
#     train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

#     #Aquire test data + its labels
#     test_set, _= collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict) 
        
#     #algo
#     mean_per_comp =analysis_8_algo(train_set, test_set, fsStim, subj_id, segment_len) 
   
#     CC12= mean_per_comp[:,0] + mean_per_comp[:,1]

#     return CC12

def analysis_9a(video_ids, subj_ids, fsStim, segment_len, train_test_plan, CCA_component, crop_dict):

    eeg_data_train_subj_list=[]
    eeg_data_test_subj_list= []
    N=len(subj_ids)
    

    for subj_id in subj_ids:
        print("loading subj:",subj_id)
        #Aquire train data
        train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

        #Aquire test data + its labels
        test_set, _= collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict)

        eeg_data_train_subj_list.append(train_set[0])
        eeg_data_test_subj_list.append(test_set[0])

    
        
    
    n_segments= eeg_data_test_subj_list[0].shape[0] #idem for all subjects
    labels_segments=test_set[2] #takes from last subject but is the same for all (except first)
    print(labels_segments)

    eeg_data_train_subj_stack = np.stack(eeg_data_train_subj_list, axis=2) #samples x channels x subjects
    eeg_data_test_subj_stack = [np.stack([eeg_data_test_subj_list[n][trial] for n in range(N)], axis=2) for trial in range(n_segments)] #list of segments, every element: samples x channels x subj
    
    
    
    

    #algo
    perm_results =analysis_9a_algo(eeg_data_train_subj_stack, eeg_data_test_subj_stack, fsStim, subj_id, segment_len, CCA_component) #segments x 1

    #  #result
    # result_vector= results_analysis_1(ISC_segments, labels_segments, fsStim, subj_id, segment_len)

    # #U-statistic
    # U_stat, p_value= U_test_statistic(ISC_segments, labels_segments)

    # return result_vector, ISC_segments, U_stat, p_value, labels_segments, corr_coeffs
    return perm_results


def analysis_9(video_ids, subj_ids, fsStim, segment_len, train_test_plan, CCA_component, crop_dict):

    eeg_data_train_subj_list=[]
    eeg_data_test_subj_list= []
    N=len(subj_ids)
    

    for subj_id in subj_ids:
        print("loading subj:",subj_id)
        #Aquire train data
        train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

        #Aquire test data + its labels
        test_set, meta= collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict)
        print(meta)
        eeg_data_train_subj_list.append(train_set[0])
        eeg_data_test_subj_list.append(test_set[0])

    
        
    
    n_segments= eeg_data_test_subj_list[0].shape[0] #idem for all subjects
    labels_segments=test_set[2] #takes from last subject but is the same for all (except first)
    print(labels_segments)

    eeg_data_train_subj_stack = np.stack(eeg_data_train_subj_list, axis=2) #samples x channels x subjects
    eeg_data_test_subj_stack = [np.stack([eeg_data_test_subj_list[n][trial] for n in range(N)], axis=2) for trial in range(n_segments)] #list of segments, every element: samples x channels x subj
    
    
    
    

    #algo
    ISC_segments, corr_coeffs =analysis_9_algo(eeg_data_train_subj_stack, eeg_data_test_subj_stack, fsStim, subj_id, segment_len, CCA_component) #segments x 1

     #result
    result_vector= results_analysis_1(ISC_segments, labels_segments, fsStim, subj_id, segment_len)

    #U-statistic
    U_stat, p_value= U_test_statistic(ISC_segments, labels_segments)

    return result_vector, ISC_segments, U_stat, p_value, labels_segments, corr_coeffs
    

def analysis_10(video_ids, subj_ids, fsStim, segment_len, train_test_plan, CCA_component, crop_dict):

    eeg_data_train_subj_list=[]
    eeg_data_test_subj_list= []
    N=len(subj_ids)
    

    for subj_id in subj_ids:
        print("loading subj:",subj_id)
        #Aquire train data
        train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

        #Aquire test data + its labels
        test_set, _= collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict)
        

        eeg_data_train_subj_list.append(train_set[0])
        eeg_data_test_subj_list.append(test_set[0])
    
    n_segments= eeg_data_test_subj_list[0].shape[0] #idem for all subjects
    labels_segments=test_set[2] #takes from last subject but is the same for all (except first)
    

    eeg_data_train_subj_stack = np.stack(eeg_data_train_subj_list, axis=2) #samples x channels x subjects
    eeg_data_test_subj_stack = [np.stack([eeg_data_test_subj_list[n][trial] for n in range(N)], axis=2) for trial in range(n_segments)] #list of segments, every element: samples x channels x subj
    
    print(eeg_data_train_subj_stack.shape)
    # print(len(eeg_data_test_subj_list))
    # print(len(eeg_data_test_subj_stack))
    # print(eeg_data_test_subj_stack[0].shape)

    #algo
    ISC_segments = analysis_10_algo(eeg_data_train_subj_stack, eeg_data_test_subj_stack, fsStim, subj_id, segment_len, CCA_component) #segments x 1

    #result
    result_vector= results_analysis_1(ISC_segments, labels_segments, fsStim, subj_id, segment_len)

    return result_vector, ISC_segments

def analysis_11(video_ids, subj_id, fsStim, segment_len, train_test_plan, crop_dict):

    #Aquire train data
    train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

    #Aquire test data + its labels
    test_set, _= collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict) 
        
    #algo
    att_acc_sig_level, dis_acc_sig_level,sig_att, sig_dis= analysis_11_algo(train_set, test_set, fsStim, segment_len)


    return att_acc_sig_level, dis_acc_sig_level, sig_att, sig_dis


def analysis_12(video_ids, subj_id, fsStim, segment_len, train_test_plan, CCA_component, crop_dict):


    #Aquire train data
    train_set= collect_train_data(train_test_plan, video_ids, subj_id, fsStim)

    #Aquire test data + its labels
    test_set, meta_data= collect_test_data(train_test_plan, video_ids, subj_id, fsStim, segment_len, crop_dict)

    #segments_idx 
    nb_segments= test_set[0].shape[0]
    
    segment_idx= np.arange(1, nb_segments+1)

    #labels
    labels=test_set[2]

    #participant
    participant= np.array([subj_id]*nb_segments)
     
    #correlations
    correlations =analysis_1_algo(train_set, test_set, fsStim, subj_id, segment_len, CCA_component) #segments x 1

    #video_nb
    video_nb = meta_data[:, 1]
    
    return segment_idx, labels, participant, correlations, video_nb


    
    

  

    






        
    
   




    




