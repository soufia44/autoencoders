# Getting Started Guide
## Deep Learning Autoencoders in Wireless Communication

Welcome! This guide will help you get started with exploring autoencoder implementations for wireless communication.

## Quick Start (3 Steps)

### Step 1: Install Dependencies

Open PowerShell in this directory and run:

```powershell
python setup.py
```

Or manually install:

```powershell
pip install -r requirements.txt
```

### Step 2: Run Quick Benchmark

Test the basic autoencoder implementation:

```powershell
python run_benchmark.py
```

This will:
- Train a 16-symbol autoencoder
- Compare against classical 16-QAM
- Generate BER vs SNR plots
- Save results to CSV

### Step 3: Explore Jupyter Notebook

For interactive exploration:

```powershell
jupyter notebook autoencoder_wireless_communication.ipynb
```

## What You've Got

### ✅ Cloned Repositories

1. **TurboAE** - State-of-the-art turbo autoencoder (NeurIPS 2019)
   - Location: `./turboae/`
   - Features: CNN/RNN encoders, iterative decoding

2. **Sequential-RNN-Decoder** - Neural network decoders (ICLR 2018)
   - Location: `./Sequential-RNN-Decoder/`
   - Features: Viterbi-like RNN, BCJR-like RNN, turbo decoder

3. **Feedback Code** - Communication with feedback
   - Location: `./feedback_code/`

### 📁 Project Files

```
├── autoencoder_wireless_communication.ipynb  # Main exploration notebook
├── run_benchmark.py                          # Quick benchmark script
├── utils_communication.py                    # Utility functions
├── setup.py                                  # Environment setup
├── requirements.txt                          # Dependencies
└── README.md                                 # Full documentation
```

## Usage Examples

### Example 1: Run Basic Benchmark

```powershell
python run_benchmark.py --epochs 50 --snr-train 7
```

Output files:
- `training_curve.png` - Training convergence
- `ber_comparison.png` - BER vs SNR plot
- `constellation.png` - Learned constellation
- `benchmark_results.csv` - Numerical results
- `autoencoder_trained.pth` - Trained model

### Example 2: Custom Configuration

```powershell
python run_benchmark.py --M 64 --hidden-dim 256 --epochs 100
```

This trains a 64-symbol autoencoder with larger hidden layers.

### Example 3: Explore TurboAE

```powershell
cd turboae
python main.py --encoder TurboAE_rate3_cnn --block_len 100 --train_snr 0
```

### Example 4: Run Benchmarks from Sequential-RNN-Decoder

```powershell
cd Sequential-RNN-Decoder
python conv_codes_benchmark.py -num_block 100 -block_len 100
```

## Understanding the Notebook

The Jupyter notebook is organized into 4 main sections:

### Section 1: Environment Setup
- Import libraries (PyTorch, NumPy, SciPy, Matplotlib)
- Check GPU availability
- Configure visualization settings

### Section 2: Implementation Exploration
- Define communication autoencoder architecture
- Implement channel models (AWGN, Rayleigh)
- Create training functions

### Section 3: Benchmarking
- Train autoencoder
- Compare against classical QAM
- Calculate BER vs SNR
- Visualize learned constellation

### Section 4: Analysis
- Discuss architectural choices
- Compare loss functions and optimizers
- Analyze practical challenges

## Key Concepts

### What is a Communication Autoencoder?

```
Input Symbols → [ENCODER] → Channel Symbols → [CHANNEL] → Received Symbols → [DECODER] → Output Symbols
                    ↓                                                               ↓
              Latent Space                                                   Reconstruction
              (Compressed)                                                    
```

### Components

1. **Encoder**: Maps discrete symbols to continuous channel symbols
   - Input: One-hot encoded symbols
   - Output: Normalized constellation points

2. **Channel**: Simulates wireless transmission
   - AWGN: Additive White Gaussian Noise
   - Rayleigh: Fading channel
   - Power constraint: Normalized to unit power

3. **Decoder**: Recovers original symbols
   - Input: Noisy received signal
   - Output: Probability distribution over symbols

### Training Process

```python
for epoch in range(epochs):
    # 1. Encode symbols
    encoded = encoder(symbols)
    
    # 2. Normalize power
    normalized = normalize(encoded)
    
    # 3. Pass through channel (add noise)
    received = channel(normalized, snr)
    
    # 4. Decode
    decoded = decoder(received)
    
    # 5. Calculate loss
    loss = cross_entropy(decoded, symbols)
    
    # 6. Update weights
    loss.backward()
    optimizer.step()
```

## Performance Metrics

### Bit Error Rate (BER)
- Fraction of bits received incorrectly
- Lower is better
- Typical target: BER < 10^-5

### Symbol Error Rate (SER)
- Fraction of symbols received incorrectly
- Related to BER by: BER ≈ SER / log2(M)

### Signal-to-Noise Ratio (SNR)
- Measure of signal quality in dB
- Higher SNR → better performance
- Training typically done at moderate SNR (5-10 dB)

## Common Issues & Solutions

### Issue: "CUDA out of memory"
**Solution**: Use smaller batch size or switch to CPU
```powershell
python run_benchmark.py --batch-size 128 --no-gpu
```

### Issue: "Module not found"
**Solution**: Install missing dependencies
```powershell
pip install -r requirements.txt
```

### Issue: Training takes too long
**Solution**: Reduce epochs or use GPU
```powershell
python run_benchmark.py --epochs 20
```

### Issue: Poor BER performance
**Solution**: Try different training SNR or more epochs
```powershell
python run_benchmark.py --snr-train 10 --epochs 100
```

## Next Steps

### Beginner Track
1. ✅ Run `python setup.py`
2. ✅ Run `python run_benchmark.py`
3. ✅ Open Jupyter notebook
4. ✅ Read through all cells
5. ⬜ Modify hyperparameters
6. ⬜ Try different SNR values

### Intermediate Track
1. ⬜ Implement custom channel model
2. ⬜ Try different loss functions
3. ⬜ Experiment with network architectures
4. ⬜ Add batch normalization
5. ⬜ Implement learning rate scheduling

### Advanced Track
1. ⬜ Explore TurboAE implementation
2. ⬜ Train Neural Turbo Decoder
3. ⬜ Implement MIMO systems
4. ⬜ Add channel state information (CSI)
5. ⬜ Test on real channel data

## Resources

### Papers
- "An Introduction to Deep Learning for the Physical Layer" (O'Shea & Hoydis, 2017)
- "Turbo Autoencoder: Deep learning based channel codes" (Jiang et al., NeurIPS 2019)
- "Communication Algorithms via Deep Learning" (Kim et al., ICLR 2018)

### Repositories
- TurboAE: https://github.com/yihanjiang/turboae
- Sequential-RNN-Decoder: https://github.com/yihanjiang/Sequential-RNN-Decoder

### Documentation
- PyTorch: https://pytorch.org/docs/
- NumPy: https://numpy.org/doc/
- SciPy: https://docs.scipy.org/

## Support

### Getting Help
1. Check README.md for detailed documentation
2. Review notebook comments and markdown cells
3. Examine existing implementations in cloned repos
4. Refer to original papers for theoretical background

### Contributing
Feel free to:
- Extend implementations
- Add new channel models
- Improve visualization
- Optimize performance
- Document findings

## Summary

You now have:
- ✅ 3 GitHub repositories cloned
- ✅ Complete Python environment setup
- ✅ Comprehensive Jupyter notebook
- ✅ Standalone benchmark script
- ✅ Utility functions for experiments
- ✅ Full documentation

**Ready to explore!** Start with:
```powershell
python run_benchmark.py
```

Then dive deeper with:
```powershell
jupyter notebook autoencoder_wireless_communication.ipynb
```

Happy exploring! 🚀
