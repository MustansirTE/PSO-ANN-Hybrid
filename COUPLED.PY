import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from PSO_ALT_ACCOUNT import particle_swarm_optimization

# Load dataset from CSV
# Download from: https://www.kaggle.com/datasets/elikplim/concrete-compressive-strength-data-set
df = pd.read_csv('concrete_data.csv')  # Update path to your CSV file

# Split features and target
X = df.iloc[:, :-1].values  # First 8 columns (features)
y = df.iloc[:, -1].values    # Last column (target: compressive strength)

# Normalize the data for better PSO performance
scaler_X = StandardScaler()
scaler_y = StandardScaler()
X_normalized = scaler_X.fit_transform(X)
y_normalized = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

# Split into train (70%) and test (30%)
X_train, X_test, y_train, y_test = train_test_split(
    X_normalized, y_normalized, test_size=0.3, random_state=42
)

print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")
print(f"Input features: {X_train.shape[1]}")


def param_shapes(layers):
    shapes = []
    for i in range(1, len(layers)):
        w_shape = (layers[i], layers[i-1])
        b_shape = (layers[i], 1)
        shapes.append((w_shape, b_shape))
    return shapes

def n_parameters(layers):
    total = 0
    for w_shape, b_shape in param_shapes(layers):
        total += w_shape[0] * w_shape[1]  # weights
        total += b_shape[0]               # biases
    return total

def vector_to_params(vec, layers):
    shapes = param_shapes(layers)
    weights = []
    biases = []
    idx = 0
    for w_shape, b_shape in shapes:
        w_size = w_shape[0] * w_shape[1]
        w = vec[idx: idx + w_size].reshape(w_shape)
        idx += w_size
        b_size = b_shape[0]
        b = vec[idx: idx + b_size].reshape(b_shape)
        idx += b_size
        weights.append(w)
        biases.append(b)
    return weights, biases

def forward(weights, biases, x, activations):
    a = np.array(x).reshape(-1, 1)
    for i in range(len(weights)):
        z = weights[i].dot(a) + biases[i]
        act = activations[i].lower()
        if act == 'relu':
            a = np.maximum(0, z)
        elif act == 'sigmoid':
            a = 1 / (1 + np.exp(-np.clip(z, -500, 500)))  # Clip to prevent overflow
        elif act == 'tanh':
            a = np.tanh(z)
        elif act == 'linear':
            a = z
        else:
            raise ValueError(f"Unknown activation: {activations[i]}")
    return a.flatten()

def ann(layers, inputs, activations, weights=None, biases=None):
    if weights is None or biases is None:
        weights = []
        biases = []
        for i in range(1, len(layers)):
            weights.append(np.random.randn(layers[i], layers[i-1]))
            biases.append(np.random.randn(layers[i], 1))
    outputs = []
    for x in inputs:
        outputs.append(forward(weights, biases, x, activations))
    return np.array(outputs)

def make_fitness(layers, activations, X, Y):
    """Create fitness function that PSO optimizes (negative MSE)"""
    def fitness(vec):
        try:
            weights, biases = vector_to_params(vec, layers)
            preds = ann(layers, X, activations, weights=weights, biases=biases)
            mse = np.mean((preds - Y)**2)
            return -mse  # Negative because PSO maximizes
        except:
            return -1e10  # Return very bad fitness on error
    return fitness

if __name__ == "__main__":
    # Define ANN architecture for 8 inputs, 1 output
    layers = [8, 16, 8, 1]  # 8 inputs -> 16 hidden -> 8 hidden -> 1 output
    activations = ['relu', 'relu', 'linear']  # Linear output for regression
    
    dim = n_parameters(layers)
    print(f"Total parameters to optimize: {dim}")
    
    # Create fitness function
    fitness_func = make_fitness(layers, activations, X_train, y_train)
    
    # Run PSO to optimize ANN parameters
    print("Starting PSO optimization...")
    best_vec, best_score = particle_swarm_optimization(
        fitness_func=fitness_func,
        dim=dim,
        bounds=[-5, 5],
        swarm_size=30,
        alpha=0.7,
        beta=1.4,
        gamma=1.4,
        delta=1.0,
        epsilon=0.5,
        max_iter=140
    )
    
    # Extract optimized weights and biases
    best_weights, best_biases = vector_to_params(best_vec, layers)
    
    # Evaluate on training set
    train_preds = ann(layers, X_train, activations, weights=best_weights, biases=best_biases)
    train_mae = mean_absolute_error(y_train, train_preds)
    train_mse = mean_squared_error(y_train, train_preds)
    
    # Evaluate on test set
    test_preds = ann(layers, X_test, activations, weights=best_weights, biases=best_biases)
    test_mae = mean_absolute_error(y_test, test_preds)
    test_mse = mean_squared_error(y_test, test_preds)
    
    print("\n=== Results ===")
    print(f"Best PSO fitness (neg MSE): {best_score:.6f}")
    print(f"\nTraining Set:")
    print(f"  MAE: {train_mae:.6f}")
    print(f"  MSE: {train_mse:.6f}")
    print(f"\nTest Set:")
    print(f"  MAE: {test_mae:.6f}")
    print(f"  MSE: {test_mse:.6f}")