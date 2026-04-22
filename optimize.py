import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from ANN import ann
from PSO import pso


def vector_to_ann_params(vector, layers):
    """
    Convert a flat parameter vector to ANN weights and biases.
    
    Args:
        vector: 1D numpy array containing all parameters
        layers: list of layer sizes [input, hidden1, ..., output]
    
    Returns:
        weights: list of weight matrices
        biases: list of bias vectors
    """
    weights = []
    biases = []
    idx = 0
    
    for i in range(1, len(layers)):
        # Extract weights for this layer
        w_size = layers[i] * layers[i-1]
        w = vector[idx:idx + w_size].reshape(layers[i], layers[i-1])
        weights.append(w)
        idx += w_size
        
        # Extract biases for this layer
        b_size = layers[i]
        b = vector[idx:idx + b_size].reshape(layers[i], 1)
        biases.append(b)
        idx += b_size
    
    return weights, biases


def calculate_param_count(layers):
    """Calculate total number of parameters needed for the ANN."""
    count = 0
    for i in range(1, len(layers)):
        count += layers[i] * layers[i-1]  # weights
        count += layers[i]  # biases
    return count


def evaluate_ann(params, layers, activations, X_data, y_data):
    """
    Evaluate ANN performance using Mean Absolute Error.
    Returns negative MAE (for maximization in PSO).
    """
    weights, biases = vector_to_ann_params(params, layers)
    
    predictions = []
    for i in range(X_data.shape[1]):
        x = X_data[:, i:i+1]
        pred = ann(layers, x, activations, weights, biases)
        predictions.append(pred[0, 0])
    
    predictions = np.array(predictions)
    mae = np.mean(np.abs(y_data - predictions))
    
    # Return negative MAE because PSO maximizes fitness
    return -mae


# Main execution
if __name__ == "__main__":
    # Load and prepare data
    print("Loading concrete strength dataset...")
    df = pd.read_csv('concrete_data.csv')
    
    # Separate features and target
    X = df.iloc[:, :-1].values.T  # Transpose for ANN format (features x samples)
    y = df.iloc[:, -1].values
    
    # Normalize the data
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X = scaler_X.fit_transform(X.T).T
    y = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    # Split into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X.T, y, test_size=0.3, random_state=42
    )
    X_train = X_train.T
    X_test = X_test.T
    
    print(f"Training samples: {X_train.shape[1]}, Test samples: {X_test.shape[1]}")
    
    # Define ANN architecture
    layers = [8, 15, 8, 1]  # 8 inputs, 2 hidden layers (10, 5 neurons), 1 output
    activations = ['relu', 'relu', 'linear']
    
    # Calculate parameter count
    param_count = calculate_param_count(layers)
    print(f"\nANN Architecture: {layers}")
    print(f"Total parameters to optimize: {param_count}")
    
    # Define fitness function for PSO
    def fitness_function(params):
        return evaluate_ann(params, layers, activations, X_train, y_train)
    
    # PSO hyperparameters
    swarmSize = 50
    informantsSize = 10
    alpha = 0.6  # inertia weight
    beta = 1.5   # cognitive weight
    gamma = 1.8  # social weight
    delta = 1.0  # global weight
    epsilon = 0.5  # velocity scale
    maxIterations = 15
    
    print("\nStarting PSO optimization...")
    best_params, best_fitness = pso(
        swarmSize=swarmSize,
        informantsSize=informantsSize,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        delta=delta,
        epsilon=epsilon,
        dim=param_count,
        fitnessFunc=fitness_function,
        maxIterations=maxIterations
    )
    
    # Evaluate on training set
    train_mae = -best_fitness
    print(f"\n{'='*50}")
    print(f"Training MAE: {train_mae:.4f}")
    
    # Evaluate on test set
    test_fitness = evaluate_ann(best_params, layers, activations, X_test, y_test)
    test_mae = -test_fitness
    print(f"Test MAE: {test_mae:.4f}")
    
    # Convert back to original scale
    train_mae_original = train_mae * scaler_y.scale_[0]
    test_mae_original = test_mae * scaler_y.scale_[0]
    print(f"\nOriginal scale:")
    print(f"Training MAE: {train_mae_original:.4f} MPa")
    print(f"Test MAE: {test_mae_original:.4f} MPa")
    print(f"{'='*50}")