import numpy as np
from PSO import pso
from ANN import ann

# -----------------------------
# 1. ANN architecture
# -----------------------------
layers = [2, 3, 1]
activations = ['relu', 'sigmoid']

# compute sizes of all weights and biases
def get_param_shapes(layers):
    shapes = []
    for i in range(len(layers) - 1):
        w_shape = (layers[i+1], layers[i])     # weights
        b_shape = (layers[i+1], 1)             # biases
        shapes.append((w_shape, b_shape))
    return shapes

shapes = get_param_shapes(layers)

total_params = sum(w[0] * w[1] + b[0] * b[1] for w, b in shapes)

# -----------------------------------------
# 2. Flatten / unflatten ANN param vectors
# -----------------------------------------
def unflatten_params(vector):
    weights = []
    biases = []
    idx = 0
    for (w_shape, b_shape) in shapes:
        w_size = w_shape[0] * w_shape[1]
        b_size = b_shape[0] * b_shape[1]

        W = vector[idx : idx + w_size].reshape(w_shape)
        idx += w_size

        B = vector[idx : idx + b_size].reshape(b_shape)
        idx += b_size

        weights.append(W)
        biases.append(B)

    return weights, biases

# -----------------------------------------
# 3. Wrapper around your ann() function
# -----------------------------------------
def ann_forward_with_params(x, params_vector):
    weights, biases = unflatten_params(params_vector)

    # modify ANN.py forward logic without touching ANN.py:
    a = np.array(x).reshape((-1,1))
    for i in range(len(weights)):
        z = np.dot(weights[i], a) + biases[i]
        func = activations[i].lower()
        if func == 'relu':
            a = np.maximum(0, z)
        elif func == 'sigmoid':
            a = 1 / (1 + np.exp(-z))
        elif func == 'tanh':
            a = np.tanh(z)
        else:
            a = z
    return a

# -----------------------------
# 4. Fitness function for PSO
# -----------------------------
# example XOR dataset
training_data = [
    (np.array([0,0]), 0),
    (np.array([0,1]), 1),
    (np.array([1,0]), 1),
    (np.array([1,1]), 0),
]

def fitnessFunc(param_vector):
    param_vector = np.array(param_vector)

    if param_vector.ndim == 0:  # scalar → expand
        param_vector = np.full(total_params, param_vector)

    correct = 0
    for x, y in training_data:
        out = ann_forward_with_params(x, param_vector)
        pred = 1 if out[0,0] > 0.5 else 0
        if pred == y:
            correct += 1
    return correct



# -----------------------------------------
# 5. Run PSO using your untouched pso()
# -----------------------------------------
best_params, best_score = pso(
    swarmSize=30,
    informantsSize=5,
    alpha=0.5, beta=1.5, gamma=1.5, delta=1.0, epsilon=0.5,
    dim=total_params,
    fitnessFunc=fitnessFunc,
    maxIterations=140
)

best_params = np.array(best_params)

if best_params.ndim == 0:  # scalar → expand
    best_params = np.full(total_params, best_params)


print("Best score:", best_score)
print("Best parameters vector:", best_params)

# test on XOR
print("\nTesting best ANN:")
for x, y in training_data:
    o = ann_forward_with_params(x, best_params)
    print(x, "->", o, "expected", y)
