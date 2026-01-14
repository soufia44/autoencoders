"""
Quick benchmark script for autoencoder-based communication systems.

This script runs a basic BER vs SNR benchmark comparing:
- Autoencoder (trained end-to-end)
- Classical 16-QAM

Usage:
    python run_benchmark.py [--epochs 50] [--snr-train 7] [--hidden-dim 128]
"""

import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import matplotlib.pyplot as plt

from utils_communication import (
    awgn_channel, qam_theoretical_ber, 
    plot_ber_comparison, plot_constellation,
    calculate_ber_from_symbols, normalize_power
)

class CommunicationAutoencoder(nn.Module):
    """Basic communication autoencoder."""
    
    def __init__(self, M=16, n_channel=2, hidden_dim=128):
        super().__init__()
        self.M = M
        self.n_channel = n_channel
        self.k = int(np.log2(M))
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(M, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_channel)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(n_channel, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, M),
            nn.Softmax(dim=1)
        )
    
    def normalize(self, x):
        """Power normalization."""
        return x * np.sqrt(self.n_channel) / torch.sqrt(torch.sum(x**2, dim=1, keepdim=True))
    
    def forward(self, x, snr_db=None):
        # Encode
        encoded = self.encoder(x)
        normalized = self.normalize(encoded)
        
        # Channel
        if snr_db is not None:
            received = awgn_channel(normalized, snr_db)
        else:
            received = normalized
        
        # Decode
        decoded = self.decoder(received)
        
        return decoded, normalized

def train_model(model, epochs, batch_size, lr, snr_train_db, device):
    """Train the autoencoder."""
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    # Generate training data
    train_labels = torch.arange(model.M).repeat(1000)
    train_data = torch.zeros(len(train_labels), model.M)
    train_data[torch.arange(len(train_labels)), train_labels] = 1
    
    dataset = TensorDataset(train_data, train_labels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model.to(device)
    model.train()
    
    print(f"Training autoencoder at SNR = {snr_train_db} dB...")
    losses = []
    
    for epoch in tqdm(range(epochs), desc="Training"):
        epoch_loss = 0
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            output, _ = model(batch_x, snr_db=snr_train_db)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        losses.append(epoch_loss / len(dataloader))
    
    print(f"Training complete! Final loss: {losses[-1]:.4f}")
    return losses

def evaluate_ber(model, snr_range, num_samples, device):
    """Evaluate BER at different SNR values."""
    
    model.eval()
    model.to(device)
    
    ber_values = []
    
    print("Evaluating BER across SNR range...")
    for snr in tqdm(snr_range, desc="SNR"):
        with torch.no_grad():
            # Generate test data
            test_labels = torch.randint(0, model.M, (num_samples,))
            test_data = torch.zeros(num_samples, model.M)
            test_data[torch.arange(num_samples), test_labels] = 1
            
            test_data = test_data.to(device)
            test_labels = test_labels.to(device)
            
            # Forward pass
            output, _ = model(test_data, snr_db=snr)
            predictions = torch.argmax(output, dim=1)
            
            # Calculate BER
            ber, _ = calculate_ber_from_symbols(test_labels, predictions, model.M)
            ber_values.append(ber)
    
    return ber_values

def visualize_constellation(model, device):
    """Visualize learned constellation."""
    
    model.eval()
    model.to(device)
    
    with torch.no_grad():
        # Generate all symbols
        all_symbols = torch.eye(model.M).to(device)
        
        # Encode
        encoded = model.encoder(all_symbols)
        constellation = model.normalize(encoded).cpu().numpy()
    
    # Plot
    plot_constellation(constellation, title=f"Learned Constellation (M={model.M})", show=False)
    
    return constellation

def main():
    parser = argparse.ArgumentParser(description="Benchmark autoencoder communication system")
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--snr-train', type=float, default=7.0, help='Training SNR (dB)')
    parser.add_argument('--hidden-dim', type=int, default=128, help='Hidden layer dimension')
    parser.add_argument('--M', type=int, default=16, help='Modulation order')
    parser.add_argument('--n-channel', type=int, default=2, help='Number of channel uses')
    parser.add_argument('--test-samples', type=int, default=10000, help='Test samples per SNR')
    parser.add_argument('--no-gpu', action='store_true', help='Disable GPU')
    parser.add_argument('--outdir', type=str, default='report', help='Output directory for figures/results')
    
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    
    # Setup device
    if args.no_gpu:
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("=" * 60)
    print("Autoencoder Communication System Benchmark")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Modulation order (M): {args.M}")
    print(f"Channel uses: {args.n_channel}")
    print(f"Hidden dimension: {args.hidden_dim}")
    print(f"Training SNR: {args.snr_train} dB")
    print(f"Epochs: {args.epochs}")
    print("=" * 60)
    
    # Create model
    model = CommunicationAutoencoder(
        M=args.M, 
        n_channel=args.n_channel, 
        hidden_dim=args.hidden_dim
    )
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    training_losses = train_model(
        model, 
        args.epochs, 
        args.batch_size, 
        args.lr, 
        args.snr_train, 
        device
    )
    
    # Plot training curve
    plt.figure(figsize=(10, 5))
    plt.plot(training_losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Convergence')
    plt.grid(True)
    training_curve_path = os.path.join(args.outdir, 'training_curve.png')
    plt.savefig(training_curve_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nTraining curve saved to {training_curve_path}")
    
    # Evaluate BER
    snr_range = np.arange(-4, 16, 2)
    ber_autoencoder = evaluate_ber(model, snr_range, args.test_samples, device)
    ber_qam = [qam_theoretical_ber(snr, M=args.M) for snr in snr_range]
    
    # Plot BER comparison
    ber_dict = {
        'Autoencoder': ber_autoencoder,
        f'{args.M}-QAM (Theoretical)': ber_qam
    }
    plot_ber_comparison(snr_range, ber_dict, show=False)
    ber_path = os.path.join(args.outdir, 'ber_comparison.png')
    plt.savefig(ber_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"BER comparison saved to {ber_path}")
    
    # Visualize constellation
    constellation = visualize_constellation(model, device)
    const_path = os.path.join(args.outdir, 'constellation.png')
    plt.savefig(const_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Constellation diagram saved to {const_path}")
    
    # Save results
    results = {
        'SNR_dB': snr_range.tolist(),
        'BER_Autoencoder': ber_autoencoder,
        'BER_QAM': ber_qam
    }
    
    import pandas as pd
    df = pd.DataFrame(results)
    csv_path = os.path.join(args.outdir, 'benchmark_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    
    # Save model
    model_path = os.path.join(args.outdir, 'autoencoder_trained.pth')
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")
    
    print("\n" + "=" * 60)
    print("Benchmark complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
