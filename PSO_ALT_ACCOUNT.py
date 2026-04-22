import numpy as np

def particle_swarm_optimization(
    fitness_func,
    dim,
    bounds,
    swarm_size=30,
    alpha=0.5,
    beta=1.5,
    gamma=1.5,
    delta=1.0,
    epsilon=1.0,
    max_iter=100
):
    # Initialize swarm
    particles = np.random.uniform(bounds[0], bounds[1], (swarm_size, dim))
    velocities = np.random.uniform(-abs(bounds[1]-bounds[0]), abs(bounds[1]-bounds[0]), (swarm_size, dim))
    
    personal_best_positions = np.copy(particles)
    personal_best_scores = np.array([fitness_func(p) for p in particles])
    
    # Initialize global best
    global_best_index = np.argmax(personal_best_scores)
    global_best_position = np.copy(personal_best_positions[global_best_index])
    global_best_score = personal_best_scores[global_best_index]
    
    for iteration in range(max_iter):
        for i in range(swarm_size):
            # Evaluate fitness
            fitness = fitness_func(particles[i])
            
            # Update personal best
            if fitness > personal_best_scores[i]:
                personal_best_scores[i] = fitness
                personal_best_positions[i] = np.copy(particles[i])
            
            # Update global best
            if fitness > global_best_score:
                global_best_score = fitness
                global_best_position = np.copy(particles[i])
        
        # For each particle, update velocity and position
        for i in range(swarm_size):
            # Select informants randomly (or could be all other particles)
            informants_idx = np.random.choice(swarm_size, size=5, replace=False)
            informants_best = personal_best_positions[informants_idx]
            informant_best_position = informants_best[np.argmax([fitness_func(x) for x in informants_best])]
            
            # Generate random coefficients
            b = np.random.uniform(0, beta, dim)
            c = np.random.uniform(0, gamma, dim)
            d = np.random.uniform(0, delta, dim)
            
            # Velocity update
            velocities[i] = (
                alpha * velocities[i]
                + b * (personal_best_positions[i] - particles[i])
                + c * (informant_best_position - particles[i])
                + d * (global_best_position - particles[i])
            )
            
            # Position update
            particles[i] = particles[i] + epsilon * velocities[i]
            
            # Keep within bounds
            particles[i] = np.clip(particles[i], bounds[0], bounds[1])
    
    return global_best_position, global_best_score


# Example usage
if __name__ == "__main__":
    # Example fitness function: maximize -(x^2 + y^2)
    def fitness(x):
        return -np.sum(x**2)
    
    best_pos, best_score = particle_swarm_optimization(
        fitness_func=fitness,
        dim=2,
        bounds=[-10, 10],
        swarm_size=30,
        alpha=0.7,
        beta=1.4,
        gamma=1.4,
        delta=1.0,
        epsilon=0.5,
        max_iter=100
    )
    
    print("Best position:", best_pos)
    print("Best fitness:", best_score)
