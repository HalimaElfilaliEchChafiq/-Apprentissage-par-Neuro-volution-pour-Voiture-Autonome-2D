"""
Neural Network module for 2D car AI
Implements a feedforward neural network with discrete action output (logits)
"""

import numpy as np
import settings


class NeuralNetwork:
    """
    Feedforward neural network with configurable architecture
    Produces logits for discrete action selection
    """
    
    def __init__(self, input_dim: int, hidden_sizes: list[int], output_dim: int, 
                 activation: str = "tanh", w_init_mean: float = 0.0, w_init_std: float = 0.5):
        """
        Initialize neural network
        
        Args:
            input_dim: Input dimension (e.g., number of sensors)
            hidden_sizes: List of hidden layer sizes
            output_dim: Output dimension (number of discrete actions)
            activation: Activation function ("tanh", "relu", "sigmoid")
            w_init_mean: Mean for weight initialization
            w_init_std: Standard deviation for weight initialization
        """
        self.input_dim = input_dim
        self.hidden_sizes = hidden_sizes
        self.output_dim = output_dim
        self.activation = activation.lower()
        self.w_init_mean = w_init_mean
        self.w_init_std = w_init_std
        
        # Build layer architecture
        self.layer_sizes = [input_dim] + hidden_sizes + [output_dim]
        
        # Initialize weights and biases
        self.weights = []
        self.biases = []
        
        for i in range(len(self.layer_sizes) - 1):
            in_size = self.layer_sizes[i]
            out_size = self.layer_sizes[i + 1]
            
            # Initialize weights with normal distribution
            W = np.random.normal(w_init_mean, w_init_std, (in_size, out_size))
            b = np.random.normal(w_init_mean, w_init_std, (out_size,))
            
            self.weights.append(W)
            self.biases.append(b)
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass through network
        
        Args:
            x: Input array of shape (input_dim,) or (1, input_dim)
        
        Returns:
            np.ndarray: Output logits of shape (output_dim,)
        """
        # Ensure input is 1D
        if x.ndim == 2:
            x = x.flatten()
        
        activation = x
        
        # Pass through all layers
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            # Linear transformation
            z = np.dot(activation, W) + b
            
            # Apply activation (except for output layer - we want raw logits)
            if i < len(self.weights) - 1:
                activation = self._apply_activation(z)
            else:
                # Output layer: return raw logits for discrete action selection
                activation = z
        
        return activation
    
    def _apply_activation(self, z: np.ndarray) -> np.ndarray:
        """
        Apply activation function
        
        Args:
            z: Pre-activation values
        
        Returns:
            np.ndarray: Activated values
        """
        if self.activation == "tanh":
            return np.tanh(z)
        elif self.activation == "relu":
            return np.maximum(0, z)
        elif self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        else:
            raise ValueError(f"Unknown activation function: {self.activation}")
    
    def param_size(self) -> int:
        """
        Get total number of parameters
        
        Returns:
            int: Total parameter count
        """
        total = 0
        for W, b in zip(self.weights, self.biases):
            total += W.size + b.size
        return total
    
    def get_params_flat(self) -> np.ndarray:
        """
        Get all parameters as a flat 1D array
        
        Returns:
            np.ndarray: Flattened parameter vector
        """
        params = []
        for W, b in zip(self.weights, self.biases):
            params.append(W.flatten())
            params.append(b.flatten())
        return np.concatenate(params)
    
    def set_params_flat(self, theta: np.ndarray) -> None:
        """
        Set all parameters from a flat 1D array
        
        Args:
            theta: Flattened parameter vector
        
        Raises:
            ValueError: If theta size doesn't match parameter count
        """
        if theta.size != self.param_size():
            raise ValueError(f"Parameter size mismatch: expected {self.param_size()}, got {theta.size}")
        
        idx = 0
        for i in range(len(self.weights)):
            # Extract weights
            W_size = self.weights[i].size
            W_shape = self.weights[i].shape
            self.weights[i] = theta[idx:idx + W_size].reshape(W_shape)
            idx += W_size
            
            # Extract biases
            b_size = self.biases[i].size
            self.biases[i] = theta[idx:idx + b_size]
            idx += b_size
    
    def to_dict(self) -> dict:
        """
        Serialize network to JSON-serializable dictionary
        
        Returns:
            dict: Network configuration and parameters
        """
        return {
            "input_dim": self.input_dim,
            "hidden_sizes": self.hidden_sizes,
            "output_dim": self.output_dim,
            "activation": self.activation,
            "w_init_mean": self.w_init_mean,
            "w_init_std": self.w_init_std,
            "weights": [W.tolist() for W in self.weights],
            "biases": [b.tolist() for b in self.biases]
        }
    
    @staticmethod
    def from_dict(d: dict) -> "NeuralNetwork":
        """
        Deserialize network from dictionary
        
        Args:
            d: Dictionary containing network configuration and parameters
        
        Returns:
            NeuralNetwork: Reconstructed network
        """
        # Create network with architecture
        network = NeuralNetwork(
            input_dim=d["input_dim"],
            hidden_sizes=d["hidden_sizes"],
            output_dim=d["output_dim"],
            activation=d["activation"],
            w_init_mean=d["w_init_mean"],
            w_init_std=d["w_init_std"]
        )
        
        # Load parameters
        network.weights = [np.array(W, dtype=np.float32) for W in d["weights"]]
        network.biases = [np.array(b, dtype=np.float32) for b in d["biases"]]
        
        return network


def make_network(input_dim: int = None) -> NeuralNetwork:
    """
    Factory function to create network from settings
    
    Args:
        input_dim: Input dimension (if None, uses settings.NN_INPUT_DIM)
    
    Returns:
        NeuralNetwork: Configured neural network
    """
    # Read configuration from settings
    if input_dim is None:
        input_dim = getattr(settings, "NN_INPUT_DIM", 5)
    
    hidden_sizes = getattr(settings, "NN_HIDDEN_SIZES", [16, 16])
    output_dim = getattr(settings, "NN_OUTPUT_DIM", 4)
    activation = getattr(settings, "NN_ACTIVATION", "tanh")
    w_init_mean = getattr(settings, "WEIGHT_INIT_MEAN", 0.0)
    w_init_std = getattr(settings, "WEIGHT_INIT_STD", 0.5)
    
    return NeuralNetwork(
        input_dim=input_dim,
        hidden_sizes=hidden_sizes,
        output_dim=output_dim,
        activation=activation,
        w_init_mean=w_init_mean,
        w_init_std=w_init_std
    )
