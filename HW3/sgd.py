#################################
# Your name: Yoav Weinshall
#################################


import numpy as np
import numpy.random
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
import sklearn.preprocessing

"""
Please use the provided function signature for the SGD implementation.
Feel free to add functions and other code, and submit this file with the name sgd.py
"""


def helper():
    mnist = fetch_openml('mnist_784', as_frame=False, parser='liac-arff')
    data = mnist['data']
    labels = mnist['target']

    neg, pos = "0", "8"
    train_idx = numpy.random.RandomState(0).permutation(np.where((labels[:60000] == neg) | (labels[:60000] == pos))[0])
    test_idx = numpy.random.RandomState(0).permutation(np.where((labels[60000:] == neg) | (labels[60000:] == pos))[0])

    train_data_unscaled = data[train_idx[:6000], :].astype(float)
    train_labels = (labels[train_idx[:6000]] == pos) * 2 - 1

    validation_data_unscaled = data[train_idx[6000:], :].astype(float)
    validation_labels = (labels[train_idx[6000:]] == pos) * 2 - 1

    test_data_unscaled = data[60000 + test_idx, :].astype(float)
    test_labels = (labels[60000 + test_idx] == pos) * 2 - 1

    # Preprocessing
    train_data = sklearn.preprocessing.scale(train_data_unscaled, axis=0, with_std=False)
    validation_data = sklearn.preprocessing.scale(validation_data_unscaled, axis=0, with_std=False)
    test_data = sklearn.preprocessing.scale(test_data_unscaled, axis=0, with_std=False)
    return train_data, train_labels, validation_data, validation_labels, test_data, test_labels




def SGD_hinge(data: np.ndarray, labels: np.array, C: float, eta_0: float, T: int):
    """
    Implements SGD for hinge loss.
    """
    w = np.zeros(data.shape[1])
    for t in range(1, T+1):
        eta = eta_0 / t
        i = np.random.randint(0, len(data))
        if labels[i] * np.dot(data[i], w) < 1:
            w = (1-eta)*w + C*eta*labels[i]*data[i]
        else:
            w = (1-eta)*w
    return w

#################################

# Place for additional code

def find_best_eta(
        train_data: np.ndarray,
        train_labels: np.array,
        validation_data: np.ndarray, 
        validation_labels: np.array
    ) -> float:
    """
    Finds the best eta_0 value from the given list of values.
    """
    best_eta = None
    best_accuracy = 0
    test_runs = 10
    eta_0_values = [10 **i for i in range(-5, 6)]
    accuracies = []
    for eta_0 in eta_0_values:
        accuracy = 0
        for _ in range(test_runs):
            w = SGD_hinge(train_data, train_labels, C=1.0, eta_0=eta_0, T=1000)
            predictions = np.sign(np.dot(validation_data, w))
            accuracy += np.average(predictions == validation_labels)
        mean_accuracy = accuracy / test_runs
        accuracies.append(mean_accuracy)
        if mean_accuracy > best_accuracy:
            best_accuracy = mean_accuracy
            best_eta = eta_0
    plt.plot(eta_0_values, accuracies)
    plt.xscale('log')
    plt.xlabel('eta_0')
    plt.ylabel('Validation Accuracy')
    plt.title('Validation Accuracy vs eta_0')
    plt.grid(alpha=0.3)
    plt.show()
    return best_eta


def find_best_c(
        train_data: np.ndarray,
        train_labels: np.array,
        validation_data: np.ndarray, 
        validation_labels: np.array,
        best_eta: float
    ) -> float:
    """
    Finds the best C value from the given list of values.
    """
    best_c = None
    best_accuracy = 0
    test_runs = 10
    c_values = [10 **i for i in range(-5, 6)]
    accuracies = []
    for c in c_values:
        accuracy = 0
        for _ in range(test_runs):
            w = SGD_hinge(train_data, train_labels, C=c, eta_0=best_eta, T=1000)
            predictions = np.sign(np.dot(validation_data, w))
            accuracy += np.average(predictions == validation_labels)
        mean_accuracy = accuracy / test_runs
        accuracies.append(mean_accuracy)
        if mean_accuracy > best_accuracy:
            best_accuracy = mean_accuracy
            best_c = c

    plt.plot(c_values, accuracies)
    plt.xscale('log')
    plt.xlabel('C')
    plt.ylabel('Validation Accuracy')
    plt.title('Validation Accuracy vs C')
    plt.grid(alpha=0.3)
    plt.show()

    return best_c

#################################



if __name__ == "__main__":
    train_data, train_labels, validation_data, validation_labels, test_data, test_labels = helper()
    best_eta = find_best_eta(train_data, train_labels, validation_data, validation_labels)
    best_c = find_best_c(train_data, train_labels, validation_data, validation_labels, best_eta)

    final_w = SGD_hinge(train_data, train_labels, C=best_c, eta_0=best_eta, T=20000)
    plt.imshow(np.reshape(final_w, (28, 28)), interpolation='nearest')
    plt.title(f'Final weight vector (C={best_c}, eta_0={best_eta})')
    plt.show()

    test_predictions = np.sign(np.dot(test_data, final_w))
    test_accuracy = np.average(test_predictions == test_labels)
    print(f'Test accuracy: {test_accuracy}')