# import necessary libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import random

## methods for visualization
# important: the parameters passed in the methods indicate when and for what the method will be used

# pie chart
def generate_pie_chart(df):
    # count the values of the class column
    count_classes = df["diagnosis"].value_counts()
    # set labels of diagram
    labels = ["malignant", "benign"]
    # separate the classes of the 'count classes' variable and save in sizes
    colors = ['#83a1e1', '#252850']
    sizes = [count_classes.get(-1, 0), count_classes.get(1, 0)]
    # first segment of piechart is pulled out (not necessary)
    explode = (0.1, 0)

    # create figure
    plt.figure(figsize=(7, 7))
    # create piechart; autpct: shows percentage of each segment (with one decimal place)
    plt.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%', shadow=True, startangle=140)
    plt.show()


# heatmaps of two dataframes
def generate_heatmaps(norm_train_df, relevant_feature_df):
    # create subplots: one row, two columns
    fig, axes = plt.subplots(1, 2, figsize=(10, 8))
    cmap = sns.color_palette("mako", as_cmap=True)
    # first heatmap created in first subplot-column
    # visualize only features (all columns of the df except the last are used)
    sns.heatmap(data=relevant_feature_df.iloc[:, :-1], cmap=cmap, ax=axes[0])
    # second heatmap created in second subplot-column
    # visualize only features (all columns of the df except the last are used)
    sns.heatmap(data=norm_train_df.iloc[:, :-1], cmap=cmap, ax=axes[1])
    plt.show()


# histogram
def plot_relevant_features(relevant_feature_df, relevant_features):
    # count the number od relevant features
    count_relevant_features = len(relevant_features)
    # set number of columns in the subplot
    plot_columns = 4
    # keep number of rows for the subplot variable
    # add number of features to number of columns and subtract 1. Divide through number of columns
    plot_rows = (count_relevant_features + plot_columns - 1) // plot_columns

    # create flexible subplots
    fig, axes = plt.subplots(plot_rows, plot_columns, figsize=(15, plot_rows * 4))
    # flatten axes -> easier iteration through subplots
    axes = axes.flatten()

    # iterate through the list with relevant features
    for i in range(count_relevant_features):
        # create a histplot for each relevant feature
        feature = relevant_features[i]
        sns.histplot(data=relevant_feature_df, x=feature, hue="diagnosis",
                     element="step", stat="density", common_norm=False, palette={1: '#83a1e1', -1: '#252850'}, ax=axes[i])
    plt.show()


# line plot
def generate_error_plot(error_list):
    # create figure
    plt.figure(figsize=(10, 6))
    # set x label
    plt.xlabel('epochs')
    # set y label
    plt.ylabel('error')
    # plot the values of the list
    plt.plot(error_list, label="E(w)")
    plt.show()


# barchart
def generate_bar_chart(result_df):
    # plot bar chart
    result_df.plot(kind='bar', figsize=(13, 8))
    plt.title(f'comparison of predicted and actual class')
    plt.xlabel('Row-count')
    plt.ylabel('Class')
    plt.xticks(rotation=0)
    plt.legend(loc='best')
    plt.show()


# confusion matrix
def generate_confusion_matrix(y_actual, y_pred):
    # make sure actual class value is an integer
    y_actual = y_actual.astype(int)
    # make sure predicted class values is an integer
    y_pred = y_pred.astype(int)

    # retrieves unique labels from actual class
    # doesn't matter which variable is used here because their values are the same
    labels = np.unique(y_actual)

    # initialize square matrix of the size len(labels) * len(labels)
    conf_matrix = np.zeros((len(labels), len(labels)), dtype=int)

    # zip: iterate over multiple iterables simultaneously
    # iterate over the actual and predicted class
    for actual, predicted in zip(y_actual, y_pred):
        # if both of them are 1...
        if actual == 1 and predicted == 1:
            # ...raise the count by one and put in on the index 1/1 of the matrix
            conf_matrix[1,1] += 1
        # if both them are- 1...
        elif actual == -1 and predicted == -1:
            # ...raise the count by one and put on the index 0,0 of the matrix
            conf_matrix[0,0] += 1
        # if the actual is -1 and the predicted 1...
        elif actual == -1 and predicted == 1:
            # ...raise the count by one and put on the index 0,1 of the matrix
            conf_matrix[0,1] += 1
        # if the actual is 1 and predicted is -1...
        elif actual == 1 and predicted == -1:
            # ...raise the count by one and put on the index 1,0 of the matrix
            conf_matrix[1,0] += 1

    # create figure
    plt.figure(figsize=(8, 6))
    cmap = sns.color_palette("ch:start=.2,rot=-.3", as_cmap=True)
    # create heatmap for the quadrants
    sns.heatmap(conf_matrix, annot=True, cmap=cmap, fmt="d", xticklabels=labels, yticklabels=labels)
    plt.xlabel("predicted class")
    plt.ylabel("actual class")
    plt.title("confusion matrix")
    plt.show()

def generate_pie_charts(df, df_1):
    # count the values of the class column
    count_classes = df["diagnosis"].value_counts()
    count_classes_1 = df_1["diagnosis"].value_counts()
    # set labels of diagram
    labels = ["malignant", "benign"]
    # separate the classes of the 'count classes' variable and save in sizes
    sizes = [count_classes.get(-1, 0), count_classes.get(1, 0)]
    sizes_1 = [count_classes_1.get(-1, 0), count_classes_1.get(1, 0)]
    # first segment of piechart is pulled out (not necessary)
    explode = (0.1, 0)

    # create figure
    fig, axes = plt.subplots(1, 2, figsize=(10,8))
    colors = ['#83a1e1', '#252850']
    # create piechart; autpct: shows percentage of each segment (with one decimal place)
    axes[0].pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%', shadow=True, startangle=140)
    axes[1].pie(sizes_1, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%', shadow=True, startangle=140)
    plt.show()


def generate_confusion_matrizes(y_actual, y_pred, y_actual_1, y_pred_1):
    # make sure actual class value is an integer
    y_actual = y_actual.astype(int)
    # make sure predicted class values is an integer
    y_pred = y_pred.astype(int)

    y_actual_1 = y_actual_1.astype(int)
    # make sure predicted class values is an integer
    y_pred_1 = y_pred_1.astype(int)

    # retrieves unique labels from actual class
    # doesn't matter which variable is used here because their values are the same
    labels = np.unique(y_actual)
    labels_1 = np.unique(y_actual_1)

    # initialize square matrix of the size len(labels) * len(labels)
    conf_matrix = np.zeros((len(labels), len(labels)), dtype=int)
    conf_matrix_1 = np.zeros((len(labels_1), len(labels_1)), dtype=int)

    # zip: iterate over multiple iterables simultaneously
    # iterate over the actual and predicted class
    for actual, predicted in zip(y_actual, y_pred):
        # if both of them are 1...
        if actual == 1 and predicted == 1:
            # ...raise the count by one and put in on the index 1/1 of the matrix
            conf_matrix[1,1] += 1
        # if both them are- 1...
        elif actual == -1 and predicted == -1:
            # ...raise the count by one and put on the index 0,0 of the matrix
            conf_matrix[0,0] += 1
        # if the actual is -1 and the predicted 1...
        elif actual == -1 and predicted == 1:
            # ...raise the count by one and put on the index 0,1 of the matrix
            conf_matrix[0,1] += 1
        # if the actual is 1 and predicted is -1...
        elif actual == 1 and predicted == -1:
            # ...raise the count by one and put on the index 1,0 of the matrix
            conf_matrix[1,0] += 1

    for actual_1, predicted_1 in zip(y_actual_1, y_pred_1):
        # if both of them are 1...
        if actual_1 == 1 and predicted_1 == 1:
            # ...raise the count by one and put in on the index 1/1 of the matrix
            conf_matrix_1[1,1] += 1
        # if both them are- 1...
        elif actual_1 == -1 and predicted_1 == -1:
            # ...raise the count by one and put on the index 0,0 of the matrix
            conf_matrix_1[0,0] += 1
        # if the actual is -1 and the predicted 1...
        elif actual_1 == -1 and predicted_1 == 1:
            # ...raise the count by one and put on the index 0,1 of the matrix
            conf_matrix_1[0,1] += 1
        # if the actual is 1 and predicted is -1...
        elif actual_1 == 1 and predicted_1 == -1:
            # ...raise the count by one and put on the index 1,0 of the matrix
            conf_matrix_1[1,0] += 1

    # create figure
    fig, axes = plt.subplots(1, 2, figsize=(10,8))
    cmap = sns.color_palette("ch:start=.2,rot=-.3", as_cmap=True)
    # create heatmap for the quadrants
    sns.heatmap(conf_matrix, annot=True, cmap=cmap, fmt="d", xticklabels=labels, yticklabels=labels, ax=axes[0])
    sns.heatmap(conf_matrix_1, annot=True, cmap=cmap, fmt="d", xticklabels=labels_1, yticklabels=labels_1, ax=axes[1])
    plt.xlabel("predicted class")
    plt.ylabel("actual class")
    plt.title("confusion matrix")
    plt.show()