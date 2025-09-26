# import necessary libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import random


## methods for the gradient descent algorithm
# important: the parameters passed in the methods indicate when and for what the method will be used

# calculate the weights and error
# X ist the number of feature columns, y is the class column
def gradient_descent(X, y, eta, epochs):
    # n is the number of columns
    n = X.shape[1]
    # m is the number of rows
    m = X.shape[0]
    # initialize n random weight-factors w1 (n: for each column)
    w1 = np.random.uniform(0.0, 0.1, n)
    # initialize a random bias w0
    w0 = np.random.uniform(0.0, 0.1)

    # method to calculate the prediction of a linear model for the input data
    def predict(X, w1, w0):
        # matrix-vector multiplication for every data point
        # addition of the bias
        return np.dot(X, w1) + w0

    # method to calculate the mean squared error
    def error_function(X, y, w1, w0):
        # predict(): prediction for the input data
        # calculate the mean squared error between the actual (y) and predicted class value
        # for every data point
        # np.mean: mean of the error to get only one value which represents all data points
        return 1/2 * np.mean((y - predict(X, w1, w0)) ** 2)

    # method to calculate the gradient (partial derivatives) for the weights and bias
    def grad(X, y, w1, w0):
        # predict class values and save in variable
        y_pred = predict(X, w1, w0)
        # calculate error as difference between actual and predicted class
        error = y_pred - y

        # partial derivative of w1: scalarproduct of transposed matrix (X) and the error (vector)
        # aggregates errors over all data points for every feature
        # divide through number of data points to get the mean gradient
        pd_w1 = np.dot(X.T, error) / m
        # partial derivative: mean of the error (vector) to get the error over all data points
        pd_w0 = np.mean(error)
        return pd_w1, pd_w0

    # method to update the weights and bias through their gradients
    def update(w1, w0, pd_w1, pd_w0, eta):
        # subtract the product of learning rate and gradient of w1 from w1 to create new w1
        # move w1 towards the negative gradient to minimize the error
        w1 -= eta * pd_w1
        # subtract the product of learning rate and gradient of w0 from w0 to create new w0
        # move w0 towards the negative gradient
        w0 -= eta * pd_w0
        return w1, w0

    # create empty list for the errors (to observe error-development over the iterations)
    error_list = []
    # number of epochs = number of iterations through the dataset
    for i in range(epochs):
        # calculate the gradient (partial derivatives) for weights and bias
        pd_w1, pd_w0 = grad(X, y, w1, w0)
        # update the weights and bias through their gradients
        w1, w0 = update(w1, w0, pd_w1, pd_w0, eta)

        # calculate mean squared error
        errors = error_function(X, y, w1, w0)
        # add calculated error to the list
        error_list.append(errors)
    return w1, w0, error_list


## isolated methods of gradient descent (explained above)
# prediction
def predict(X, w1, w0):
    return np.dot(X, w1) + w0

# error function
def error_function(X, y, w1, w0):
    return 1/2 * np.mean((y - predict(X, w1, w0)) ** 2)

