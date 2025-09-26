## import necessary libraries and methods
import pandas as pd

from ml_select_features_methods import*
from ml_data_analysis_methods import*
from ml_visualization_methods import*
from ml_gradient_descent_methods import*
from ml_tuning_methods import*


## 0. load training dataframe
train_df = pd.read_csv('/Users/anne/PycharmProjects/Semester4/machine_learning/semester_project'
                          '/breast-cancer_train.csv')


## 1. data analysis
# normalize training dataframe
norm_df = load_and_normalize_data('/Users/anne/PycharmProjects/Semester4/'                      
                                  'machine_learning/semester_project/breast-cancer_train.csv')

# split normalized training dataframe
norm_train_df, norm_valid_df = split_data(norm_df, validation_size=0.33)

# calculate basic statistics
max, min, mean = get_statistics(train_df)
print(max, min, mean)

print(" ")
print(50 * "-")


## 2. select relevant features and create new dataframes
# choose relevant features (= those with less than 45% histogram-intersection)
relevant_features = get_relevant_features(norm_train_df, threshold=45)

# create two new dataframes (training-training & validation) with only the relevant features
relevant_feature_df = get_relevant_feature_dfs(norm_train_df, relevant_features)
relevant_valid_feature_df = get_relevant_feature_dfs(norm_valid_df, relevant_features)

# seperate traindata into features and class
X, y = separate_data(relevant_feature_df)
# seperate validation data in feature and class
X_val, y_val = separate_data(relevant_valid_feature_df)

print(" ")
print(50 * "-")


## 3. tune hyperparameter (learning rate and epochs)
# calculate best learning rate and epochs for seperated data
best_eta, best_epoch, accuracy = tune_eta_and_epochs(X, y, X_val, y_val)

print(" ")
print(50 * "-")


## 4. apply algorithm to train the model with best learning rate and epochs
# get best weights for each column, bias and error list
w1, w0, error_list = gradient_descent(X, y, best_eta, best_epoch)

# class prediction for validation data
y_val_pred = predict(X_val, w1, w0)
y_val_pred_class = (np.where(y_val_pred >= 0, 1, -1))

# calculate best error for validation data and best accuracy
val_error = error_function(X_val, y_val, w1, w0)
val_accuracy = np.mean(y_val_pred_class == y_val)
print(f"lowest error of validation data: {val_error}")

print(" ")
print(50 * "-")

# create dataframe with predicted and actual class
result_df = pd.DataFrame({"actual_diagnosis": y_val,
                          "predicted_diagnosis": y_val_pred_class})


## 5. Visualize relevant results
# piechart to see total class-distribution
generate_pie_chart(norm_df)

# heatmap for normalized training data and relevant features
generate_heatmaps(norm_train_df, relevant_feature_df)
# heatmap for normalized relevant features of training and validation data
generate_heatmaps(relevant_feature_df, relevant_valid_feature_df)

# histograms for the relevant features
plot_relevant_features(relevant_feature_df, relevant_features)

# error-plot to visualize the error-development during training
generate_error_plot(error_list)

# bar chart to compare predicted and actual class
# not absolutely necessary -> basically same result as confusion matrix
generate_bar_chart(result_df)

# confusion matrix to visualize the result
generate_confusion_matrix(y_val, y_val_pred_class)



## 6. apply model on test data
# load test dataframe
test_df = pd.read_csv('/Users/anne/PycharmProjects/Semester4/machine_learning'
                      '/semester_project/breast-cancer_test.csv')

# normalize test dataframe
norm_test_df = load_and_normalize_data('/Users/anne/PycharmProjects/Semester4/'
                                       'machine_learning/semester_project/breast-cancer_test.csv')

# calculate basic statistics
max, min, mean = get_statistics(test_df)
print(max, min, mean)

# create new dataframe with the selected relevant features from above
relevant_test_feature_df = get_relevant_feature_dfs(norm_test_df, relevant_features)

# seperate test data into features and class
X_test, y_test = separate_data(relevant_test_feature_df)

# class prediction for test data
y_test_pred = predict(X_test, w1, w0)
y_test_pred_class = (np.where(y_test_pred >= 0, 1, -1))

#calculate best error and accuracy for test data
test_error = error_function(X_test, y_test, w1, w0)
test_accuracy = np.mean(y_test_pred_class == y_test)
print(" ")
print(50 * "-")
print(f"lowest error of the test data: {test_error}.")
print(" ")
print(f"accuracy for the test data: {test_accuracy}.")


# create dataframe with actual and predicted class of the test data
test_result_df = pd.DataFrame({"actual_diagnosis": y_test,
                          "predicted_diagnosis": y_test_pred_class})

# visualize relevant results
# pie chart of total class-distribution
generate_pie_chart(norm_test_df)

# bar chart to compare predicted and actual class
# not absolutely necessary -> basically same result as confusion matrix
generate_bar_chart(test_result_df)

# confusion matrix to visualize the result
generate_confusion_matrix(y_test, y_test_pred_class)

generate_pie_charts(train_df, test_df)

generate_confusion_matrizes(y_val, y_val_pred_class, y_test, y_test_pred_class)