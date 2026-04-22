import numpy as np

class Particle:
    def __init__(self, dim):
        self.position = np.random.uniform(-1.0, 1.0, size=dim)
        self.velocity = np.random.uniform(-0.1, 0.1, size=dim)
        self.best_position = self.position.copy()
        self.best_fitness = 0
        self.fitness = 0
        self.informants = []

def pso(swarm_size, informants_size, dim, alpha, beta, gamma, delta, eps, fitness_func):
    P = []
    for i in range(swarm_size):
        P.append(Particle(dim))
    best = None
    for p in P:
        other_p = [i for i in range(swarm_size) if P[i] != p ]
        p.informants = np.random.choice(other_p, min(informants_size, len(other_p)), replace=False)

    while True:
        #Finding best particle with most fitness
        for x in P:
            if best == None or fitness_func(x) > fitness_func(best):
                best = x
        
        #finding best fitness position for each particle
        for x in P:
            fitness = fitness_func(x.position)
            if fitness > x.best_fitness:
                x.best_fitness = fitness
                x.best_position = x.position.copy()
            
        #Evaluating fitness for each informant and finding global best fitness position from them
        for x in P:
            informant_best_fitness = 0
            informant_best_pos = None
            for i in x.informants:    
                if i.best_fitness > informant_best_fitness:
                    informant_best_fitness = i.best_fitness
                    informant_best_pos = i.best_position
            global_best_pos = informant_best_pos

        
        
        

print(np.random.choice([1,2,3,4], min(3,2), replace=False))