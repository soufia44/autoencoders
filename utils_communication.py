"""
Utility functions for autoencoder-based communication systems.

This module provides helper functions for:
- Channel modeling
- Performance metrics
- Visualization
- Data generation
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.special import erfc

def generate_symbols(num_samples, M):
    """
    Generate random symbols.
    
    Args:
        num_samples: Number of symbols to generate
        M: Modulation order (constellation size)
        
    Returns:
        labels: Symbol indices
        one_hot: One-hot encoded symbols
    """
    labels = np.random.randint(0, M, num_samples)
    one_hot = np.zeros((num_samples, M))
    one_hot[np.arange(num_samples), labels] = 1
    return labels, one_hot

def awgn_channel(signal, snr_db):
    """
    Apply AWGN channel.
    
    Args:
        signal: Input signal (numpy array or torch tensor)
        snr_db: Signal-to-Noise Ratio in dB
        
    Returns:
        Noisy signal
    """
    is_torch = isinstance(signal, torch.Tensor)
    
    if is_torch:
        signal_power = torch.mean(signal**2)
        snr_linear = 10 ** (snr_db / 10.0)
        noise_power = signal_power / snr_linear
        noise = torch.randn_like(signal) * torch.sqrt(noise_power)
    else:
        signal_power = np.mean(signal**2)
        snr_linear = 10 ** (snr_db / 10.0)
        noise_power = signal_power / snr_linear
        noise = np.random.randn(*signal.shape) * np.sqrt(noise_power)
    
    return signal + noise

def rayleigh_channel(signal, snr_db):
    """
    Apply Rayleigh fading channel with AWGN.
    
    Args:
        signal: Input signal
        snr_db: Signal-to-Noise Ratio in dB
        
    Returns:
        Faded and noisy signal
    """
    is_torch = isinstance(signal, torch.Tensor)
    
    if is_torch:
        # Generate Rayleigh fading coefficient
        h_real = torch.randn_like(signal) / np.sqrt(2)
        h_imag = torch.randn_like(signal) / np.sqrt(2)
        h = torch.sqrt(h_real**2 + h_imag**2)
        
        # Apply fading
        faded = signal * h
    else:
        # Generate Rayleigh fading coefficient
        h_real = np.random.randn(*signal.shape) / np.sqrt(2)
        h_imag = np.random.randn(*signal.shape) / np.sqrt(2)
        h = np.sqrt(h_real**2 + h_imag**2)
        
        # Apply fading
        faded = signal * h
    
    # Add AWGN
    return awgn_channel(faded, snr_db)

def calculate_ber_from_symbols(true_labels, predicted_labels, M):
    """
    Calculate Bit Error Rate from symbol errors.
    
    Args:
        true_labels: True symbol indices
        predicted_labels: Predicted symbol indices
        M: Modulation order
        
    Returns:
        ber: Bit Error Rate
        ser: Symbol Error Rate
    """
    is_torch = isinstance(true_labels, torch.Tensor)
    
    if is_torch:
        symbol_errors = (predicted_labels != true_labels).sum().item()
        total_symbols = true_labels.numel()
    else:
        symbol_errors = np.sum(predicted_labels != true_labels)
        total_symbols = len(true_labels)
    
    ser = symbol_errors / total_symbols
    
    # Approximate BER (Gray coding assumption)
    k = int(np.log2(M))
    ber = ser / k
    
    return ber, ser

def qam_theoretical_ber(snr_db, M=16):
    """
    Calculate theoretical BER for M-QAM in AWGN.
    
    Args:
        snr_db: SNR in dB (can be scalar or array)
        M: Modulation order (must be perfect square)
        
    Returns:
        ber: Theoretical Bit Error Rate
    """
    snr_linear = 10 ** (snr_db / 10.0)
    k = int(np.log2(M))
    
    # Approximate BER for square M-QAM
    ber = (2 / k) * (1 - 1/np.sqrt(M)) * erfc(np.sqrt(3 * k * snr_linear / (2 * (M - 1))))
    
    return ber

def plot_ber_comparison(snr_range, ber_dict, title="BER vs SNR Comparison", show=True):
    """
    Plot BER comparison for multiple methods.
    
    Args:
        snr_range: Array of SNR values in dB
        ber_dict: Dictionary of {method_name: ber_values}
        title: Plot title
    """
    plt.figure(figsize=(12, 7))
    
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*']
    
    for idx, (method, ber_values) in enumerate(ber_dict.items()):
        marker = markers[idx % len(markers)]
        plt.semilogy(snr_range, ber_values, marker=marker, label=method, 
                    linewidth=2, markersize=8)
    
    plt.xlabel('SNR (dB)', fontsize=12)
    plt.ylabel('Bit Error Rate (BER)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, which='both', alpha=0.3)
    plt.legend(fontsize=11)
    plt.ylim([1e-6, 1])
    plt.tight_layout()
    if show:
        plt.show()

def plot_constellation(points, labels=None, title="Constellation Diagram", show=True):
    """
    Plot constellation diagram.
    
    Args:
        points: Nx2 array of constellation points (I, Q)
        labels: Optional labels for each point
        title: Plot title
    """
    plt.figure(figsize=(10, 10))
    
    M = len(points)
    colors = plt.cm.viridis(np.linspace(0, 1, M))
    
    plt.scatter(points[:, 0], points[:, 1], s=200, c=colors, 
               edgecolors='black', linewidth=2)
    
    # Add labels
    if labels is None:
        labels = [f'{i:0{int(np.log2(M))}b}' for i in range(M)]
    
    for i, (x, y) in enumerate(points):
        plt.annotate(labels[i], (x, y), fontsize=10, 
                    ha='center', va='bottom', fontweight='bold')
    
    plt.xlabel('In-phase (I)', fontsize=12)
    plt.ylabel('Quadrature (Q)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    if show:
        plt.show()

def plot_training_curve(losses, title="Training Loss", show=True):
    """
    Plot training loss curve.
    
    Args:
        losses: List of loss values
        title: Plot title
    """
    plt.figure(figsize=(10, 5))
    plt.plot(losses, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if show:
        plt.show()

def normalize_power(signal, power=1.0):
    """
    Normalize signal to have specific average power.
    
    Args:
        signal: Input signal
        power: Target average power
        
    Returns:
        Normalized signal
    """
    is_torch = isinstance(signal, torch.Tensor)
    
    if is_torch:
        current_power = torch.mean(signal**2, dim=1, keepdim=True)
        normalized = signal * torch.sqrt(power / current_power)
    else:
        current_power = np.mean(signal**2, axis=1, keepdims=True)
        normalized = signal * np.sqrt(power / current_power)
    
    return normalized

def bits_to_symbols(bits, M):
    """
    Convert bit array to symbol indices.
    
    Args:
        bits: Binary array
        M: Modulation order
        
    Returns:
        Symbol indices
    """
    k = int(np.log2(M))
    bits = bits.reshape(-1, k)
    symbols = np.sum(bits * 2**np.arange(k)[::-1], axis=1)
    return symbols

def symbols_to_bits(symbols, M):
    """
    Convert symbol indices to bit array.
    
    Args:
        symbols: Symbol indices
        M: Modulation order
        
    Returns:
        Binary array
    """
    k = int(np.log2(M))
    bits = np.zeros((len(symbols), k), dtype=int)
    
    for i in range(k):
        bits[:, i] = (symbols >> (k - 1 - i)) & 1
    
    return bits.flatten()

class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience=10, min_delta=0.0001):
        """
        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False
    
    def __call__(self, loss):
        """
        Check if training should stop.
        
        Args:
            loss: Current loss value
            
        Returns:
            True if training should stop
        """
        if self.best_loss is None:
            self.best_loss = loss
        elif loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = loss
            self.counter = 0
        
        return self.should_stop

def save_results(results, filename):
    """
    Save experimental results to file.
    
    Args:
        results: Dictionary of results
        filename: Output filename
    """
    import pandas as pd
    
    df = pd.DataFrame(results)
    df.to_csv(filename, index=False)
    print(f"Results saved to {filename}")

def load_results(filename):
    """
    Load experimental results from file.
    
    Args:
        filename: Input filename
        
    Returns:
        Dictionary of results
    """
    import pandas as pd
    
    df = pd.read_csv(filename)
    return df.to_dict('list')
