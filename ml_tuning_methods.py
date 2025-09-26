# import necessary libraries and methods
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import random

from ml_gradient_descent_methods import*


## hyperparameter tuning
# important: the parameters passed in the methods indicate when and for what the method will be used

# tune learning rate and epochs
def tune_eta_and_epochs(X, y, X_val, y_val):
    # set some useful examples for learning rate
    eta_values = [0.001, 0.01, 0.03, 0.05, 0.1]
    # set some useful examples for the number of epochs
    epoch_values = [100, 500, 1000, 1500, 2000]
    # put the 'best eta' on the first index of the value-list
    best_eta = eta_values[0]
    # put the 'best epoch' on the first index of the value-list
    best_epoch = epoch_values[0]
    # set the variable for the validation accuracy to zero
    best_val_accuracy = 0

    # iterate through the list with learning rates
    for eta in eta_values:
        # iterate through the list with epochs while iterating through the learning rates
        for epoch in epoch_values:

            # apply gradient descent method to calculate the weights and error
            w1, w0, error_list = gradient_descent(X, y, eta, epoch)

            # class prediction for the validation data
            y_val_pred = predict(X_val, w1, w0)
            y_val_pred_class = np.where(y_val_pred >= 0, 1, -1)

            # calculate the accuracy of the validation data
            val_accuracy = np.mean(y_val_pred_class == y_val)

            # compare the validation accuracy with the best validation accuracy
            # if the validation accuracy is higher than the other
            if val_accuracy > best_val_accuracy:
                # set the validation accuracy as best validation accuracy,...
                best_val_accuracy = val_accuracy
                # ...eta as best eta...
                best_eta = eta
                # ...and epoch as best epoch
                best_epoch = epoch
                #print(f"Neue beste Kombination: Lernrate = {eta}, Zyklen = {epoch}, Genauigkeit = {val_accuracy}")

    print(f"best learning-rate: {best_eta} with best amount of cycles: {best_epoch} and an accuracy of: {best_val_accuracy}")
    return best_eta, best_epoch, best_val_accuracy