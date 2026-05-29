from analysis_pipeline import *

analyses = {
    1: run_analysis_1,
    "1d": run_analysis_1d, 
    2: run_analysis_2,
    3: run_analysis_3,
    4: run_analysis_4,
    5: run_analysis_5,
    8: run_analysis_8,
    9: run_analysis_9,
    "9a": run_analysis_9a,
    11: run_analysis_11,
    12: run_analysis_12,
 
}

RUN_ANALYSIS = 11
analyses[RUN_ANALYSIS]()
