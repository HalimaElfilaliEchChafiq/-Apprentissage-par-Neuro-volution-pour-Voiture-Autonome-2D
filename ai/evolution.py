"""
Genetic Algorithm module for neural network evolution
Implements tournament selection, uniform crossover, and Gaussian mutation
"""

import numpy as np
import settings


class GeneticAlgorithm:
    """
    Genetic algorithm for evolving neural network parameters
    Uses elitism, tournament selection, uniform crossover, and Gaussian mutation
    """
    
    def __init__(self, param_size: int, seed: int = None):
        """
        Initialize genetic algorithm
        
        Args:
            param_size: Number of parameters per individual (theta dimension)
            seed: Random seed for reproducibility (if None, uses settings.GLOBAL_SEED)
        """
        self.param_size = param_size
        
        # Read hyperparameters from settings
        self.population_size = getattr(settings, "POPULATION_SIZE", 50)
        self.elite_count = getattr(settings, "ELITE_COUNT", 5)
        self.tournament_k = getattr(settings, "TOURNAMENT_K", 3)
        self.crossover_rate = getattr(settings, "CROSSOVER_RATE", 0.7)
        self.mutation_rate = getattr(settings, "MUTATION_RATE", 0.1)
        self.mutation_strength = getattr(settings, "MUTATION_STRENGTH", 0.1)
        
        # Weight initialization parameters
        self.weight_init_mean = getattr(settings, "WEIGHT_INIT_MEAN", 0.0)
        self.weight_init_std = getattr(settings, "WEIGHT_INIT_STD", 0.5)
        
        # Initialize random number generator
        if seed is None:
            seed = getattr(settings, "GLOBAL_SEED", 42)
        self.rng = np.random.default_rng(seed)
        
        # Initialize population with random parameters
        self.population = []
        for _ in range(self.population_size):
            theta = self.rng.normal(self.weight_init_mean, self.weight_init_std, self.param_size)
            self.population.append(theta)
        
        # Track generation and best individual
        self.generation = 0
        self.best_theta = None
        self.best_fitness = -np.inf
        self.last_fitnesses = None
    
    def ask(self) -> list[np.ndarray]:
        """
        Get current population for evaluation
        
        Returns:
            list[np.ndarray]: List of parameter vectors (theta) to evaluate
        """
        return self.population
    
    def tell(self, fitnesses: list[float]) -> dict:
        """
        Update population based on fitness values
        
        Args:
            fitnesses: List of fitness values aligned with population from ask()
        
        Returns:
            dict: Statistics about current generation
                - "best": Best fitness in current generation
                - "mean": Mean fitness
                - "std": Standard deviation of fitness
                - "best_idx": Index of best individual
                - "generation": Current generation number
        
        Raises:
            ValueError: If fitnesses length doesn't match population size
        """
        if len(fitnesses) != self.population_size:
            raise ValueError(f"Fitnesses length {len(fitnesses)} doesn't match population size {self.population_size}")
        
        fitnesses = np.array(fitnesses, dtype=np.float32)
        self.last_fitnesses = fitnesses
        
        # Update best individual
        best_idx = np.argmax(fitnesses)
        if fitnesses[best_idx] > self.best_fitness:
            self.best_fitness = float(fitnesses[best_idx])
            self.best_theta = self.population[best_idx].copy()
        
        # Compute statistics
        stats = {
            "best": float(fitnesses[best_idx]),
            "mean": float(np.mean(fitnesses)),
            "std": float(np.std(fitnesses)),
            "best_idx": int(best_idx),
            "generation": self.generation
        }
        
        # Create next generation
        next_population = []
        
        # Step 1: Elitism - preserve best individuals
        elite_indices = np.argsort(fitnesses)[-self.elite_count:]
        for idx in elite_indices:
            next_population.append(self.population[idx].copy())
        
        # Step 2: Fill remaining population with offspring
        while len(next_population) < self.population_size:
            # Tournament selection for two parents
            parent1 = self._tournament_selection(fitnesses)
            parent2 = self._tournament_selection(fitnesses)
            
            # Crossover
            if self.rng.random() < self.crossover_rate:
                child = self._uniform_crossover(parent1, parent2)
            else:
                # No crossover, copy one parent
                child = parent1.copy() if self.rng.random() < 0.5 else parent2.copy()
            
            # Mutation
            child = self._mutate(child)
            
            next_population.append(child)
        
        # Ensure exact population size
        self.population = next_population[:self.population_size]
        
        # Increment generation counter
        self.generation += 1
        
        return stats
    
    def _tournament_selection(self, fitnesses: np.ndarray) -> np.ndarray:
        """
        Select an individual using tournament selection
        
        Args:
            fitnesses: Array of fitness values for current population
        
        Returns:
            np.ndarray: Selected individual (theta)
        """
        # Randomly select k individuals for tournament
        tournament_indices = self.rng.choice(self.population_size, size=self.tournament_k, replace=False)
        tournament_fitnesses = fitnesses[tournament_indices]
        
        # Select best from tournament
        winner_idx = tournament_indices[np.argmax(tournament_fitnesses)]
        return self.population[winner_idx]
    
    def _uniform_crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> np.ndarray:
        """
        Perform uniform crossover between two parents
        
        Args:
            parent1: First parent parameter vector
            parent2: Second parent parameter vector
        
        Returns:
            np.ndarray: Child parameter vector
        """
        # Generate random mask (0 or 1 for each gene)
        mask = self.rng.random(self.param_size) < 0.5
        
        # Child inherits genes from parents based on mask
        child = np.where(mask, parent1, parent2)
        
        return child
    
    def _mutate(self, individual: np.ndarray) -> np.ndarray:
        """
        Apply Gaussian mutation to individual
        
        Args:
            individual: Parameter vector to mutate
        
        Returns:
            np.ndarray: Mutated parameter vector
        """
        # Create mutation mask (which genes to mutate)
        mutation_mask = self.rng.random(self.param_size) < self.mutation_rate
        
        # Apply Gaussian noise to selected genes
        noise = self.rng.normal(0, self.mutation_strength, self.param_size)
        individual = individual + mutation_mask * noise
        
        return individual
    
    def get_best(self) -> tuple[np.ndarray, float]:
        """
        Get best individual found so far
        
        Returns:
            tuple: (best_theta, best_fitness)
        """
        if self.best_theta is None:
            # No evaluation done yet, return random individual
            return self.population[0].copy(), self.best_fitness
        return self.best_theta.copy(), self.best_fitness
    
    def state_dict(self) -> dict:
        """
        Serialize GA state to JSON-serializable dictionary
        
        Returns:
            dict: Complete GA state including population and RNG state
        """
        # Get RNG state
        rng_state = self.rng.bit_generator.state
        
        # Convert RNG state to serializable format
        rng_state_serializable = {
            "bit_generator": rng_state["bit_generator"],
            "state": {
                "state": int(rng_state["state"]["state"]),
                "inc": int(rng_state["state"]["inc"])
            }
        }
        
        return {
            "param_size": self.param_size,
            "population_size": self.population_size,
            "elite_count": self.elite_count,
            "tournament_k": self.tournament_k,
            "crossover_rate": self.crossover_rate,
            "mutation_rate": self.mutation_rate,
            "mutation_strength": self.mutation_strength,
            "weight_init_mean": self.weight_init_mean,
            "weight_init_std": self.weight_init_std,
            "generation": self.generation,
            "best_fitness": float(self.best_fitness),
            "best_theta": self.best_theta.tolist() if self.best_theta is not None else None,
            "population": [theta.tolist() for theta in self.population],
            "last_fitnesses": self.last_fitnesses.tolist() if self.last_fitnesses is not None else None,
            "rng_state": rng_state_serializable
        }
    
    @staticmethod
    def load_state_dict(d: dict) -> "GeneticAlgorithm":
        """
        Deserialize GA from state dictionary
        
        Args:
            d: Dictionary containing GA state
        
        Returns:
            GeneticAlgorithm: Reconstructed GA instance
        """
        # Create GA instance without initializing population
        ga = object.__new__(GeneticAlgorithm)
        
        # Restore hyperparameters
        ga.param_size = d["param_size"]
        ga.population_size = d["population_size"]
        ga.elite_count = d["elite_count"]
        ga.tournament_k = d["tournament_k"]
        ga.crossover_rate = d["crossover_rate"]
        ga.mutation_rate = d["mutation_rate"]
        ga.mutation_strength = d["mutation_strength"]
        ga.weight_init_mean = d["weight_init_mean"]
        ga.weight_init_std = d["weight_init_std"]
        
        # Restore generation and best individual
        ga.generation = d["generation"]
        ga.best_fitness = d["best_fitness"]
        ga.best_theta = np.array(d["best_theta"], dtype=np.float32) if d["best_theta"] is not None else None
        
        # Restore population
        ga.population = [np.array(theta, dtype=np.float32) for theta in d["population"]]
        
        # Restore last fitnesses
        ga.last_fitnesses = np.array(d["last_fitnesses"], dtype=np.float32) if d["last_fitnesses"] is not None else None
        
        # Restore RNG state
        ga.rng = np.random.default_rng()
        rng_state_dict = d["rng_state"]
        rng_state = {
            "bit_generator": rng_state_dict["bit_generator"],
            "state": {
                "state": rng_state_dict["state"]["state"],
                "inc": rng_state_dict["state"]["inc"]
            }
        }
        ga.rng.bit_generator.state = rng_state
        
        return ga
