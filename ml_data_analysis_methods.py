# import necessary libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import random

## methods for data analysis
# important: the parameters passed in the methods indicate when and for what the method will be used

# load dataframe and normalize data for further processing
def load_and_normalize_data(filepath):
    df = pd.read_csv(filepath)               # create dataframe (df)
    df_wout_diagnosis = df.iloc[:, 1:30]     # create df without the class-column

    # normalize df through calculating the mean for each column of df without the class column
    # divide the difference of the mean from actual value through the standard deviation of the value
    norm_df = (df_wout_diagnosis - df_wout_diagnosis.mean()) / df_wout_diagnosis.std()
    norm_df["diagnosis"] = df["diagnosis"]   # add class-column to the normalized df
    return norm_df


# split dataframe in two separated dfs
# validation size is the portion of the original df that is separated
def split_data(df, validation_size=0.33):
    # select random rows of the df; as many as given through the validation size
    # copy them into a new df
    norm_valid_df = df.sample(frac=validation_size).copy()

    # delete the rows which are now in the validation df from original training df
    norm_train_df = df.drop(norm_valid_df.index).reset_index(drop=True)
    return norm_train_df, norm_valid_df


# seperate class columns and features
def separate_data(df):
    # select all feature-columns (all columns except the last)
    X = df.iloc[:,:-1].values
    # select the class-column (only the last column)
    y = df.iloc[:,-1].values
    return X, y


# get basic statistics of a df such as maximum, minimum and arithmetic mean
def get_statistics(df):
    # iterate through all columns of df
    for col, column in df.iloc[:, 1:].items():
        # calculate maximum
        max = df[col].max()
        # calculate minimum
        min = df[col].min()
        # calculate arithmetic mean
        mean = df[col].mean()
        print(f"{col}: maximum: {max}, minimum: {min}, arithmetic mean: {mean}")
    return max, min, mean


# calculate the intersection of two histograms in percent
def histogram_intersection(h1, h2):
    # calculate the minimum for every bin of the histogram and create new array
    minimum = np.minimum(h1, h2)
    # calculate the sum of the elements in the minimum-array which is the shared area
    intersection = np.sum(minimum)
    # calculate sum of both histograms -> total area of both histograms
    total_area = np.sum(h1) + np.sum(h2)
    # divide twice the intersection through the total area and get percentage (*100)
    percentage = (2 * intersection / total_area) * 100
    return percentage
