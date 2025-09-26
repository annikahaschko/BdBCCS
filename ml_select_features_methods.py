# import necessary libraries and methods
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import random

from ml_data_analysis_methods import*


## methods to select relevant features
# important: the parameters passed in the methods indicate when and for what the method will be used

# choose relevant features
# relevant features are those with an histogram-intersection below the threshold
def get_relevant_features(norm_df, threshold=45):
    # select the rows that belong to the class 1
    class_0 = norm_df[norm_df['diagnosis'] == 1]
    # select the rows that belong to the class -1
    class_1 = norm_df[norm_df['diagnosis'] == -1]
    # create empty list to save the features
    relevant_features = []

    # iterate through all columns of the df except the last (class)
    for feature in norm_df.columns[:-1]:
        # choose specific values of a feature for the class and divides the range of values into equal intervalls
        # calculate the histogram of the feature for  class 1; density: normalizes histogram
        hist_class_0, bin_edges = np.histogram(class_0[feature], bins=10, density=True)

        # choose specific values of the feature for the class and uses same bin-size
        # calculate histogram of the feature for the class -1; density: normalizes histogram
        hist_class_1, _ = np.histogram(class_1[feature], bins=bin_edges, density=True)

        # calculates the intersection of the both histograms (find method in data analysis)
        intersection_percentage = histogram_intersection(hist_class_0, hist_class_1)
        # if the intersection-percentage is lower than the threshold...
        if intersection_percentage < threshold:
            # ...then add the feature to the list
            relevant_features.append(feature)
            print(f"{feature} chosen with an intersection of {intersection_percentage:.2f} %")
    return relevant_features


# create a (new) df with only the relevant features
def get_relevant_feature_dfs(norm_df, relevant_features):
    # select the relevant-feature-columns of the df and add the class-column
    relevant_feature_df = norm_df[relevant_features + ["diagnosis"]]
    return relevant_feature_df





