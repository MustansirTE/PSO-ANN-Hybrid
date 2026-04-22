import numpy as np

def pso(swarmSize, informantsSize, alpha, beta, gamma, delta, epsilon, dim, fitnessFunc, maxIterations):
    particles = []
    
    for i in range(swarmSize):
        particles.append({
            "position": np.random.uniform(-1.0, 1.0, size=dim),  # CHANGED: position is now a vector
            "velocity": np.random.uniform(-0.1, 0.1, size=dim),   # CHANGED: velocity is now a vector
            "best_position": None,
            "best_fitness": -np.inf,
            "informants": []
        })
        
    for p in particles:
        for i in range(swarmSize):
            if particles[i] is not p:  # CHANGED: compare by identity instead of !=
                p["informants"].append(particles[i])
        p["informants"] = np.random.choice(p["informants"], min(informantsSize, len(p["informants"])), replace=False)  # CHANGED: added replace=False for safety

    best = None
    globalBestScore = -np.inf
    globalBestPosition = None

    for i in range(maxIterations):
        for p in particles:
            if best is None or fitnessFunc(p["position"]) > fitnessFunc(best["position"]):
                best = p
                bestFitness = fitnessFunc(p["position"])
                if bestFitness > globalBestScore:
                    globalBestScore = bestFitness
                    globalBestPosition = np.copy(p["position"])
        
        for p in particles:
            fitnessP = fitnessFunc(p["position"])
            fitnessI = None
            for informant in p["informants"]:
                informant_fitness = fitnessFunc(informant["position"])
                if fitnessI is None or informant_fitness > fitnessI:
                    fitnessI = informant_fitness
            fitnessA = fitnessFunc(best["position"])
            # CHANGED: vectorized velocity update
            cognitiveWeight = np.random.uniform(0.0, beta, size=dim)  # CHANGED
            socialWeight = np.random.uniform(0.0, gamma, size=dim)    # CHANGED
            globalWeight = np.random.uniform(0.0, delta, size=dim)    # CHANGED
            p["velocity"] = (alpha * p["velocity"] + 
                              cognitiveWeight * (fitnessP - p["position"]) + 
                              socialWeight * (fitnessI - p["position"]) + 
                              globalWeight * (fitnessA - p["position"]))

        for p in particles:
            # inside pso loop, after updating position
            p["position"] = np.clip(p["position"] + epsilon * p["velocity"], -10, 10)  # CHANGED: clipping


    return globalBestPosition, globalBestScore


# Example usage with a vector fitness function
if __name__ == "__main__":
    def fitnessFunc(x):
        return -np.sum(x**2)

    bestp, bests = pso(30, 5, 0.5, 1.5, 1.5, 1.0, 0.5, 10, fitnessFunc, 100)  # CHANGED: dim=10
    print(f"Best position: {bestp}, Best score: {bests}")
