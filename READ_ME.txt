# EEG-based Decoding of Absolute Visual Attention to Naturalistic Video Footage
--------------------------------------------
Master Thesis  
Myrthe Geentjens  

KU Leuven  
Academic Year 2025–2026  

Contact: myrthegeentjens@gmail.com
#--------------------------------------------

This repository contains the code and analysis pipeline accompanying the master's thesis on absolute visual attention decoding (aVAD) using Canonical Correlation Analysis (CCA), and Correlated Component Analysis (CorrCA).

## 1 - Repository Structure

- `data/` : preprocessed EEG/EOG data and gaze data for all participants (one pickle file per video)
- `features/` : video features per video

Main pipeline scripts:
- `Analysis_AVAD.py' : main file to run the different pipelines of analysis_pipeline.py
- `preprocessing_pipeline.py' : pipeline for preprocessing the data (EEG,EOG,gaze)
- `bad_channels_check_raw_data.py' : code to help identifying the bad channels (needed as input in  preprocessing_pipeline.py)
- `gaze_processing.py' : code to analyze the gaze data

Core modules and helper functions:
- `analysis_pipeline.py' : pipelines for all analysis_pipeline
- `algo.py' : the code for the CCA and CorrCA [1]
- `aVAD_functions.py' : functions used in analysis_pipeline.py
- `distractors.json' : dictionary of placement of disctractors in the experimental protocol
- `map_gaze_confound.py' : functions needed in gaze_processing.py [1]
- `permutation_test.py' : function used in aVAD_functions.py
- `utils.py' : helper functions [1]
- `vputils.py' : helper functions [1]

## 2. Reproducing the Results

### 2.1 Preprocessing

- Identify the bad channels: bad_channels_check_raw_data.py
- Pipeline: preprocessing_pipeline.py

### 2.2 Gaze processing 

- Pipeline: gaze_processing.py

### 2.3 Analysis

- Pipelines: Analysis_AVAD.py

- Inputs:
   - fsStim: sample frequency of video stimulus
   - segment_len: length of CCA segments in seconds
   - subj_ids: ID of subjects used in analysis 
   - CCA_component: CCA components combined into a metric (idem for CorrCA, but for ISC)--> further referred to as "CCA metric" or "ISC metric"
        - 1: only CC1
        - 2: only CC2
        - 3: CC1+CC2 
        - 4: Biggest of CC1,CC2,CC3
        - 5: Sum of 2 biggest components
    - video_ids: ID of videos used in the analysis
    - crop_dict: dictionary that indicates the seconds that need to be cropped for every video, resulting in homogenous (label-wise) 60s CCA segments
    - train_test_plan= dictionary that gives the train-test split 
        - train_test_plan_5a: attentive vs Math Task
        - train_test_plan_5a_pod: attentive vs Podcast

- Outputs:
    - run_analysis_1:
        - compute CCA metrics for all segments
        - reported via mean per condition per subject
    - run_analysis_1d
        - compute CCA metrics for all segments
        - report boxplots 
    - run_analysis_2
        - compute CCA metrics for all segments
        - reported via mean per segment 
    - run_analysis_3
        - compute CCA metrics for pairwise segments with identical video content but different label
        - reported via boxplots
        - U test with BH correction 
    - run_analysis_4
        - compute CCA metrics for all segments
        - U test per subject with BH correction
    - run_analysis_5
        - compute CCA metrics for all segments
        - U test per for all subjects
    - run_analysis_8
        - significance level for CCA correlations
    - run_analysis_9
        - ISC metric for all segments
        - U test
    - run_analysis_9a
        - significance level for CorrCA correlations
    - run_analysis_11
        - MM accuracies for all attentive and all distracted data
        - reported via boxplots
    - run_analysis_12
        - LMM for CCA metric
        - intercept beta_0, p value


Sources:
[1] Y. Yao, A. Stebner, T. Tuytelaars, S. Geirnaert, and A. Bertrand. Identifying temporal correlations between natural single-shot videos and EEG signals. Journal of Neural Engineering, 21(1):016018, 2 2024.