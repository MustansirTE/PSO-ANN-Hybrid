import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from ANN import ann
from PSO import pso
import time
import json


def vector_to_ann_params(vector, layers):
    """Convert flat parameter vector to ANN weights and biases."""
    weights = []
    biases = []
    idx = 0
    
    for i in range(1, len(layers)):
        w_size = layers[i] * layers[i-1]
        w = vector[idx:idx + w_size].reshape(layers[i], layers[i-1])
        weights.append(w)
        idx += w_size
        
        b_size = layers[i]
        b = vector[idx:idx + b_size].reshape(layers[i], 1)
        biases.append(b)
        idx += b_size
    
    return weights, biases


def calculate_param_count(layers):
    """Calculate total number of parameters needed for the ANN."""
    count = 0
    for i in range(1, len(layers)):
        count += layers[i] * layers[i-1]
        count += layers[i]
    return count


def evaluate_ann(params, layers, activations, X_data, y_data):
    """Evaluate ANN performance using Mean Absolute Error."""
    weights, biases = vector_to_ann_params(params, layers)
    
    predictions = []
    for i in range(X_data.shape[1]):
        x = X_data[:, i:i+1]
        pred = ann(layers, x, activations, weights, biases)
        predictions.append(pred[0, 0])
    
    predictions = np.array(predictions)
    mae = np.mean(np.abs(y_data - predictions))
    
    return -mae


def run_single_experiment(layers, activations, X_train, y_train, X_test, y_test,
                          swarmSize, informantsSize, alpha, beta, gamma, delta, 
                          epsilon, maxIterations):
    """Run a single PSO optimization experiment."""
    param_count = calculate_param_count(layers)
    
    def fitness_function(params):
        return evaluate_ann(params, layers, activations, X_train, y_train)
    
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
    
    train_mae = -best_fitness
    test_fitness = evaluate_ann(best_params, layers, activations, X_test, y_test)
    test_mae = -test_fitness
    
    return train_mae, test_mae


def run_multiple_trials(layers, activations, X_train, y_train, X_test, y_test,
                       swarmSize, informantsSize, alpha, beta, gamma, delta,
                       epsilon, maxIterations, num_trials=10):
    """Run multiple trials and return statistics."""
    train_maes = []
    test_maes = []
    
    print(f"  Running {num_trials} trials...", end=" ", flush=True)
    
    for trial in range(num_trials):
        train_mae, test_mae = run_single_experiment(
            layers, activations, X_train, y_train, X_test, y_test,
            swarmSize, informantsSize, alpha, beta, gamma, delta,
            epsilon, maxIterations
        )
        train_maes.append(train_mae)
        test_maes.append(test_mae)
        print(f"{trial+1}", end=" ", flush=True)
    
    print("Done!")
    
    return {
        'train_mae_mean': np.mean(train_maes),
        'train_mae_std': np.std(train_maes),
        'test_mae_mean': np.mean(test_maes),
        'test_mae_std': np.std(test_maes),
        'train_maes': train_maes,
        'test_maes': test_maes
    }


# ============================================================================
# EXPERIMENT 1: ANN ARCHITECTURE - NUMBER OF HIDDEN LAYERS
# ============================================================================
def experiment_1_layers(X_train, y_train, X_test, y_test, scaler_y):
    """Investigate effect of number of hidden layers."""
    print("\n" + "="*70)
    print("EXPERIMENT 1: Effect of Number of Hidden Layers")
    print("="*70)
    
    # Test different architectures with varying number of hidden layers
    architectures = [
        ([8, 1], ['linear'], "No hidden layers"),
        ([8, 10, 10, 1], ['relu', 'relu', 'linear'], "2 hidden layers (10, 10)"),
        ([8, 15, 10, 5, 1], ['relu', 'relu', 'relu', 'linear'], "3 hidden layers (15, 10, 5)")
    ]
    
    # Fixed PSO parameters
    pso_params = {
        'swarmSize': 50,
        'informantsSize': 5,
        'alpha': 0.7,
        'beta': 1.5,
        'gamma': 1.5,
        'delta': 1.0,
        'epsilon': 0.5,
        'maxIterations': 10
    }
    
    results = []
    
    for layers, activations, description in architectures:
        print(f"\nTesting: {description}")
        print(f"  Architecture: {layers}")
        print(f"  Parameters: {calculate_param_count(layers)}")
        
        stats = run_multiple_trials(
            layers, activations, X_train, y_train, X_test, y_test,
            num_trials=10,
            **pso_params
        )
        
        # Convert to original scale
        train_mae_orig = stats['train_mae_mean'] * scaler_y.scale_[0]
        test_mae_orig = stats['test_mae_mean'] * scaler_y.scale_[0]
        train_std_orig = stats['train_mae_std'] * scaler_y.scale_[0]
        test_std_orig = stats['test_mae_std'] * scaler_y.scale_[0]
        
        results.append({
            'description': description,
            'layers': layers,
            'num_params': calculate_param_count(layers),
            'train_mae': train_mae_orig,
            'train_std': train_std_orig,
            'test_mae': test_mae_orig,
            'test_std': test_std_orig
        })
        
        print(f"  Train MAE: {train_mae_orig:.4f} ± {train_std_orig:.4f} MPa")
        print(f"  Test MAE:  {test_mae_orig:.4f} ± {test_std_orig:.4f} MPa")
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv('experiment1_layers.csv', index=False)
    
    # Plot results
    plt.figure(figsize=(12, 6))
    x = range(len(results))
    labels = [r['description'] for r in results]
    
    plt.subplot(1, 2, 1)
    plt.errorbar(x, [r['train_mae'] for r in results], 
                 yerr=[r['train_std'] for r in results], 
                 marker='o', capsize=5, label='Training')
    plt.errorbar(x, [r['test_mae'] for r in results], 
                 yerr=[r['test_std'] for r in results], 
                 marker='s', capsize=5, label='Testing')
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.ylabel('MAE (MPa)')
    plt.title('Effect of Number of Hidden Layers')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.subplot(1, 2, 2)
    plt.bar(x, [r['num_params'] for r in results])
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.ylabel('Number of Parameters')
    plt.title('Model Complexity')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig('experiment1_layers.png', dpi=300, bbox_inches='tight')
    print("\n  Results saved to: experiment1_layers.csv and experiment1_layers.png")
    
    return results


# ============================================================================
# EXPERIMENT 2: ANN ARCHITECTURE - NEURONS PER LAYER
# ============================================================================
def experiment_2_neurons(X_train, y_train, X_test, y_test, scaler_y):
    """Investigate effect of number of neurons in hidden layers."""
    print("\n" + "="*70)
    print("EXPERIMENT 2: Effect of Number of Neurons per Layer")
    print("="*70)
    
    # Test different numbers of neurons (keeping 2 hidden layers)
    architectures = [
        ([8, 5, 5, 1], ['relu', 'relu', 'linear'], "5, 5 neurons"),
        ([8, 10, 5, 1], ['relu', 'relu', 'linear'], "10, 5 neurons"),
        ([8, 20, 10, 1], ['relu', 'relu', 'linear'], "20, 10 neurons")
    ]
    
    pso_params = {
        'swarmSize': 50,
        'informantsSize': 5,
        'alpha': 0.7,
        'beta': 1.5,
        'gamma': 1.5,
        'delta': 1.0,
        'epsilon': 0.5,
        'maxIterations': 10
    }
    
    results = []
    
    for layers, activations, description in architectures:
        print(f"\nTesting: {description}")
        print(f"  Architecture: {layers}")
        print(f"  Parameters: {calculate_param_count(layers)}")
        
        stats = run_multiple_trials(
            layers, activations, X_train, y_train, X_test, y_test,
            num_trials=10,
            **pso_params
        )
        
        train_mae_orig = stats['train_mae_mean'] * scaler_y.scale_[0]
        test_mae_orig = stats['test_mae_mean'] * scaler_y.scale_[0]
        train_std_orig = stats['train_mae_std'] * scaler_y.scale_[0]
        test_std_orig = stats['test_mae_std'] * scaler_y.scale_[0]
        
        results.append({
            'description': description,
            'layers': layers,
            'num_params': calculate_param_count(layers),
            'train_mae': train_mae_orig,
            'train_std': train_std_orig,
            'test_mae': test_mae_orig,
            'test_std': test_std_orig
        })
        
        print(f"  Train MAE: {train_mae_orig:.4f} ± {train_std_orig:.4f} MPa")
        print(f"  Test MAE:  {test_mae_orig:.4f} ± {test_std_orig:.4f} MPa")
    
    df = pd.DataFrame(results)
    df.to_csv('experiment2_neurons.csv', index=False)
    
    # Plot
    plt.figure(figsize=(10, 6))
    x = range(len(results))
    labels = [r['description'] for r in results]
    
    plt.errorbar(x, [r['train_mae'] for r in results], 
                 yerr=[r['train_std'] for r in results], 
                 marker='o', capsize=5, label='Training')
    plt.errorbar(x, [r['test_mae'] for r in results], 
                 yerr=[r['test_std'] for r in results], 
                 marker='s', capsize=5, label='Testing')
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.ylabel('MAE (MPa)')
    plt.title('Effect of Number of Neurons per Layer')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('experiment2_neurons.png', dpi=300, bbox_inches='tight')
    
    print("\n  Results saved to: experiment2_neurons.csv and experiment2_neurons.png")
    
    return results


# ============================================================================
# EXPERIMENT 3: ACTIVATION FUNCTIONS
# ============================================================================
def experiment_3_activations(X_train, y_train, X_test, y_test, scaler_y):
    """Investigate effect of activation functions."""
    print("\n" + "="*70)
    print("EXPERIMENT 3: Effect of Activation Functions")
    print("="*70)
    
    # Test different activation functions (keeping architecture constant)
    base_layers = [8, 10, 5, 1]
    activation_configs = [
        (['relu', 'relu', 'linear'], "ReLU, ReLU, Linear"),
        (['tanh', 'tanh', 'linear'], "Tanh, Tanh, Linear"),
        (['sigmoid', 'sigmoid', 'linear'], "Sigmoid, Sigmoid, Linear"),
        (['relu', 'tanh', 'linear'], "ReLU, Tanh, Linear"),
        (['tanh', 'relu', 'linear'], "Tanh, ReLU, Linear"),
    ]
    
    pso_params = {
        'swarmSize': 50,
        'informantsSize': 5,
        'alpha': 0.7,
        'beta': 1.5,
        'gamma': 1.5,
        'delta': 1.0,
        'epsilon': 0.5,
        'maxIterations': 10
    }
    
    results = []
    
    for activations, description in activation_configs:
        print(f"\nTesting: {description}")
        
        stats = run_multiple_trials(
            base_layers, activations, X_train, y_train, X_test, y_test,
            num_trials=10,
            **pso_params
        )
        
        train_mae_orig = stats['train_mae_mean'] * scaler_y.scale_[0]
        test_mae_orig = stats['test_mae_mean'] * scaler_y.scale_[0]
        train_std_orig = stats['train_mae_std'] * scaler_y.scale_[0]
        test_std_orig = stats['test_mae_std'] * scaler_y.scale_[0]
        
        results.append({
            'description': description,
            'train_mae': train_mae_orig,
            'train_std': train_std_orig,
            'test_mae': test_mae_orig,
            'test_std': test_std_orig
        })
        
        print(f"  Train MAE: {train_mae_orig:.4f} ± {train_std_orig:.4f} MPa")
        print(f"  Test MAE:  {test_mae_orig:.4f} ± {test_std_orig:.4f} MPa")
    
    df = pd.DataFrame(results)
    df.to_csv('experiment3_activations.csv', index=False)
    
    # Plot
    plt.figure(figsize=(10, 6))
    x = range(len(results))
    labels = [r['description'] for r in results]
    
    plt.errorbar(x, [r['train_mae'] for r in results], 
                 yerr=[r['train_std'] for r in results], 
                 marker='o', capsize=5, label='Training')
    plt.errorbar(x, [r['test_mae'] for r in results], 
                 yerr=[r['test_std'] for r in results], 
                 marker='s', capsize=5, label='Testing')
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.ylabel('MAE (MPa)')
    plt.title('Effect of Activation Functions')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('experiment3_activations.png', dpi=300, bbox_inches='tight')
    
    print("\n  Results saved to: experiment3_activations.csv and experiment3_activations.png")
    
    return results


# ============================================================================
# EXPERIMENT 4: SWARM SIZE vs ITERATIONS (Fixed Budget)
# ============================================================================
def experiment_4_budget(X_train, y_train, X_test, y_test, scaler_y):
    """Investigate best allocation of fixed evaluation budget."""
    print("\n" + "="*70)
    print("EXPERIMENT 4: Swarm Size vs Iterations (Budget = 1500)")
    print("="*70)
    
    base_layers = [8, 10, 5, 1]
    base_activations = ['relu', 'relu', 'linear']
    
    budget = 1500
    # Different ways to allocate the budget
    configs = [
        (10, 150, "Swarm=10, Iter=150"),
        (15, 100, "Swarm=15, Iter=100"),
        (30, 50, "Swarm=30, Iter=50"),
        (50, 30, "Swarm=50, Iter=30"),
        (75, 20, "Swarm=75, Iter=20"),
        (150, 10, "Swarm=150, Iter=10"),
    ]
    
    base_pso_params = {
        'informantsSize': 5,
        'alpha': 0.7,
        'beta': 1.5,
        'gamma': 1.5,
        'delta': 1.0,
        'epsilon': 0.5,
    }
    
    results = []
    
    for swarm_size, iterations, description in configs:
        print(f"\nTesting: {description}")
        print(f"  Budget check: {swarm_size} × {iterations} = {swarm_size * iterations}")
        
        stats = run_multiple_trials(
            base_layers, base_activations, X_train, y_train, X_test, y_test,
            swarmSize=swarm_size,
            maxIterations=iterations,
            num_trials=10,
            **base_pso_params
        )
        
        train_mae_orig = stats['train_mae_mean'] * scaler_y.scale_[0]
        test_mae_orig = stats['test_mae_mean'] * scaler_y.scale_[0]
        train_std_orig = stats['train_mae_std'] * scaler_y.scale_[0]
        test_std_orig = stats['test_mae_std'] * scaler_y.scale_[0]
        
        results.append({
            'swarm_size': swarm_size,
            'iterations': iterations,
            'description': description,
            'train_mae': train_mae_orig,
            'train_std': train_std_orig,
            'test_mae': test_mae_orig,
            'test_std': test_std_orig
        })
        
        print(f"  Train MAE: {train_mae_orig:.4f} ± {train_std_orig:.4f} MPa")
        print(f"  Test MAE:  {test_mae_orig:.4f} ± {test_std_orig:.4f} MPa")
    
    df = pd.DataFrame(results)
    df.to_csv('experiment4_budget.csv', index=False)
    
    # Plot
    plt.figure(figsize=(10, 6))
    x = range(len(results))
    labels = [r['description'] for r in results]
    
    plt.errorbar(x, [r['train_mae'] for r in results], 
                 yerr=[r['train_std'] for r in results], 
                 marker='o', capsize=5, label='Training')
    plt.errorbar(x, [r['test_mae'] for r in results], 
                 yerr=[r['test_std'] for r in results], 
                 marker='s', capsize=5, label='Testing')
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.ylabel('MAE (MPa)')
    plt.title('Effect of Budget Allocation (Total Evaluations = 1500)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('experiment4_budget.png', dpi=300, bbox_inches='tight')
    
    print("\n  Results saved to: experiment4_budget.csv and experiment4_budget.png")
    
    return results


# ============================================================================
# EXPERIMENT 5: PSO ACCELERATION COEFFICIENTS
# ============================================================================
def experiment_5_coefficients(X_train, y_train, X_test, y_test, scaler_y):
    """Investigate effect of PSO acceleration coefficients."""
    print("\n" + "="*70)
    print("EXPERIMENT 5: PSO Acceleration Coefficients")
    print("="*70)
    
    base_layers = [8, 10, 5, 1]
    base_activations = ['relu', 'relu', 'linear']
    
    # Test different coefficient configurations
    configs = [
        # (beta, gamma, delta, description)
        (2.0, 2.0, 1.0, "High Cognitive & Social (β=2.0, γ=2.0)"),
        (1.5, 1.5, 1.0, "Balanced (β=1.5, γ=1.5) - Baseline"),
        (1.0, 1.0, 1.0, "Conservative (β=1.0, γ=1.0)"),
        (2.5, 0.5, 1.0, "Cognitive Bias (β=2.5, γ=0.5)"),
        (0.5, 2.5, 1.0, "Social Bias (β=0.5, γ=2.5)"),
        (1.5, 1.5, 2.0, "Strong Global (β=1.5, γ=1.5, δ=2.0)"),
    ]
    
    base_pso_params = {
        'swarmSize': 30,
        'informantsSize': 5,
        'alpha': 0.7,
        'epsilon': 0.5,
        'maxIterations': 50
    }
    
    results = []
    
    for beta, gamma, delta, description in configs:
        print(f"\nTesting: {description}")
        
        stats = run_multiple_trials(
            base_layers, base_activations, X_train, y_train, X_test, y_test,
            beta=beta,
            gamma=gamma,
            delta=delta,
            num_trials=10,
            **base_pso_params
        )
        
        train_mae_orig = stats['train_mae_mean'] * scaler_y.scale_[0]
        test_mae_orig = stats['test_mae_mean'] * scaler_y.scale_[0]
        train_std_orig = stats['train_mae_std'] * scaler_y.scale_[0]
        test_std_orig = stats['test_mae_std'] * scaler_y.scale_[0]
        
        results.append({
            'beta': beta,
            'gamma': gamma,
            'delta': delta,
            'description': description,
            'train_mae': train_mae_orig,
            'train_std': train_std_orig,
            'test_mae': test_mae_orig,
            'test_std': test_std_orig
        })
        
        print(f"  Train MAE: {train_mae_orig:.4f} ± {train_std_orig:.4f} MPa")
        print(f"  Test MAE:  {test_mae_orig:.4f} ± {test_std_orig:.4f} MPa")
    
    df = pd.DataFrame(results)
    df.to_csv('experiment5_coefficients.csv', index=False)
    
    # Plot
    plt.figure(figsize=(12, 6))
    x = range(len(results))
    labels = [r['description'] for r in results]
    
    plt.errorbar(x, [r['train_mae'] for r in results], 
                 yerr=[r['train_std'] for r in results], 
                 marker='o', capsize=5, label='Training')
    plt.errorbar(x, [r['test_mae'] for r in results], 
                 yerr=[r['test_std'] for r in results], 
                 marker='s', capsize=5, label='Testing')
    plt.xticks(x, labels, rotation=45, ha='right')
    plt.ylabel('MAE (MPa)')
    plt.title('Effect of PSO Acceleration Coefficients')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('experiment5_coefficients.png', dpi=300, bbox_inches='tight')
    
    print("\n  Results saved to: experiment5_coefficients.csv and experiment5_coefficients.png")
    
    return results


# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    print("="*70)
    print("HYPERPARAMETER INVESTIGATION FOR ANN-PSO")
    print("="*70)
    
    # Load and prepare data
    print("\nLoading concrete strength dataset...")
    df = pd.read_csv('concrete_data.csv')
    
    X = df.iloc[:, :-1].values.T
    y = df.iloc[:, -1].values
    
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X = scaler_X.fit_transform(X.T).T
    y = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X.T, y, test_size=0.3, random_state=42
    )
    X_train = X_train.T
    X_test = X_test.T
    
    print(f"Training samples: {X_train.shape[1]}, Test samples: {X_test.shape[1]}")
    
    # Run all experiments
    start_time = time.time()
    
    exp1_results = experiment_1_layers(X_train, y_train, X_test, y_test, scaler_y)
    exp2_results = experiment_2_neurons(X_train, y_train, X_test, y_test, scaler_y)
    exp3_results = experiment_3_activations(X_train, y_train, X_test, y_test, scaler_y)
    exp4_results = experiment_4_budget(X_train, y_train, X_test, y_test, scaler_y)
    exp5_results = experiment_5_coefficients(X_train, y_train, X_test, y_test, scaler_y)
    
    elapsed_time = time.time() - start_time
    
    print("\n" + "="*70)
    print("ALL EXPERIMENTS COMPLETED!")
    print("="*70)
    print(f"Total time: {elapsed_time/60:.2f} minutes")
    print("\nGenerated files:")
    print("  - experiment1_layers.csv & .png")
    print("  - experiment2_neurons.csv & .png")
    print("  - experiment3_activations.csv & .png")
    print("  - experiment4_budget.csv & .png")
    print("  - experiment5_coefficients.csv & .png")
    print("\nAnalyze these results to understand hyperparameter effects!")