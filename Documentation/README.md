# Deep Learning Autoencoders in Wireless Communication
## Project Setup and Exploration Guide

This project explores deep learning autoencoder implementations for wireless communication systems.

## Cloned Repositories

1. **TurboAE** - Turbo Autoencoder for communication (NeurIPS 2019)
   - Path: `./turboae/`
   - Main files: `main.py`, `trainer.py`, `encoders.py`, `decoders.py`
   
2. **Sequential-RNN-Decoder** - RNN-based communication decoders
   - Path: `./Sequential-RNN-Decoder/`
   - Includes: Viterbi-like RNN, BCJR-like RNN, Neural Turbo Decoder
   
3. **Feedback Code** - Communication with feedback mechanisms
   - Path: `./feedback_code/`

## Environment Setup

### Prerequisites
- Python 3.10+
- CUDA (optional, for GPU acceleration)

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch {torch.__version__} installed')"
```

## Project Structure

```
projet benj/
├── requirements.txt                          # Python dependencies
├── autoencoder_wireless_communication.ipynb  # Main exploration notebook
├── figure/                                   # Figures and diagrams
├── turboae/                                  # TurboAE implementation
├── Sequential-RNN-Decoder/                   # RNN decoder implementations
└── feedback_code/                            # Feedback mechanism code
```

## Quick Start

### 1. Jupyter Notebook Exploration
```bash
jupyter notebook autoencoder_wireless_communication.ipynb
```

This notebook includes:
- Environment setup and verification
- Basic autoencoder implementation
- BER vs SNR benchmarking
- Comparison with classical QAM
- Visualization of learned constellations

### 2. Running TurboAE Examples

```bash
cd turboae
python main.py --help
```

Example training command:
```bash
python main.py --encoder TurboAE_rate3_cnn --decoder TurboAE_rate3_cnn \
               --block_len 100 --num_block 100 --train_snr 0
```

### 3. Running Sequential-RNN-Decoder

Benchmark convolutional codes:
```bash
cd Sequential-RNN-Decoder
python conv_codes_benchmark.py -num_block 100 -block_len 100 \
                                -snr_test_start -1.5 -snr_test_end 2.0 \
                                -snr_points 8
```

Train Neural Turbo Decoder:
```bash
python turbo_neural_decoder_train.py -num_block 1000 -block_len 100 \
                                      -train_snr -1.5
```

## Key Experiments

### Experiment 1: Basic Autoencoder Training
- **Objective**: Train end-to-end communication autoencoder
- **Configuration**: M=16, n_channel=2, hidden_dim=128
- **Expected Output**: BER vs SNR curve, learned constellation

### Experiment 2: Loss Function Comparison
- **Objective**: Compare MSE vs Cross-Entropy loss
- **Metrics**: Training convergence, final BER

### Experiment 3: Optimizer Comparison
- **Objective**: Compare Adam vs SGD vs RMSprop
- **Metrics**: Convergence speed, stability

### Experiment 4: Architecture Exploration
- **Objective**: Test different network depths and widths
- **Metrics**: Accuracy vs computational cost

## Benchmarking Results

### Performance Metrics
- **Bit Error Rate (BER)** vs Signal-to-Noise Ratio (SNR)
- **Training Convergence Speed**
- **Computational Efficiency**

### Baseline Comparison
- Classical 16-QAM (theoretical)
- Turbo codes
- Convolutional codes

## Key Findings

### Architectural Choices
- Deeper networks: Better accuracy, longer training
- Hidden dimensions: Trade-off between capacity and overfitting
- Activation functions: ReLU provides stable gradients

### Loss Functions
- **MSE**: Better for continuous reconstruction
- **Cross-Entropy**: Better for discrete symbol classification

### Optimization
- **Adam**: Fast convergence, adaptive learning
- **SGD**: Stable but slower

### Practical Challenges
1. Hyperparameter sensitivity
2. Computational demands
3. Generalization across channel conditions

## Visualization Examples

The notebook generates:
- BER vs SNR comparison plots
- Training loss curves
- Learned constellation diagrams
- Symbol error distribution

## Hardware Requirements

### Minimum
- CPU: Multi-core processor
- RAM: 8 GB
- Storage: 2 GB

### Recommended
- GPU: NVIDIA GPU with CUDA support
- RAM: 16 GB
- Storage: 5 GB

## References

1. **TurboAE**: "Turbo Autoencoder: Deep learning based channel codes for point-to-point communication channels" (NeurIPS 2019)
2. **Sequential-RNN-Decoder**: "Communication Algorithms via Deep Learning" (ICLR 2018)
3. **Deep Learning for Communications**: O'Shea & Hoydis, IEEE Transactions on Cognitive Communications

## Troubleshooting

### Common Issues

**Issue**: CUDA out of memory
**Solution**: Reduce batch size or use CPU

**Issue**: Import errors from cloned repos
**Solution**: Check Python path or install missing dependencies

**Issue**: Slow training
**Solution**: Use GPU acceleration or reduce model complexity

## Contributing

To extend this project:
1. Add new channel models (Rician, Nakagami)
2. Implement MIMO systems
3. Explore attention mechanisms
4. Add channel state information (CSI) feedback

## License

Refer to individual repository licenses:
- TurboAE: MIT License
- Sequential-RNN-Decoder: MIT License

## Contact & Support

For questions about implementations, refer to:
- Original repository issues
- Research paper authors
- Community forums

---

**Last Updated**: December 28, 2025
