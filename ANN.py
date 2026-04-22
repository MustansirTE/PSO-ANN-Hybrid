import numpy as np


def ann(layers, inputs, activations, weights=None, biases=None):
    if weights is None or biases is None:
        weights = []
        biases = []
        for i in range(1,len(layers)):
            layer_weight = [np.random.randn(layers[i],layers[i-1])]
            layer_bias = [np.random.randn(layers[i],1)]
            biases.append(layer_bias)
            weights.append(layer_weight)
    
    a = inputs
    for i in range(len(layers)-1):
        z = np.dot(weights[i], a) + biases[i]
        if activations[i].lower() == 'relu':
            a = np.maximum(0,z)
        elif activations[i] == 'sigmoid':
            a = 1 / (1 + np.exp(-np.clip(z, -500, 500)))  # CHANGED: clip z
        elif activations[i] == 'tanh':
            a = np.tanh(np.clip(z, -500, 500))
        elif activations[i].lower() == 'linear':
            a = z
        else:
            print("Please enter valid activation functions!")
    return a


#print(ann([2,3,1],[[1],[2]], ['relu','sigmoid']))
