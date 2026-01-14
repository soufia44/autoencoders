# GitHub Importation (Workspace Summary)

This file lists the codebases imported from GitHub into this workspace (folders that are not “custom project scripts”).

## 1) TurboAE (NeurIPS 2019)
- **Folder**: `turboae/`
- **What it is**: Research code for “Turbo Autoencoder / DeepTurbo” style end-to-end channel coding with encoder–channel–decoder training.
- **Key entry points / scripts**:
  - `turboae/main.py` (main training/testing driver)
  - `turboae/channel_ae.py` (channel wrapper used in the end-to-end pipeline)
- **Core modules**:
  - `turboae/encoders.py`
  - `turboae/decoders.py`
  - `turboae/trainer.py`
  - `turboae/interleavers.py`
  - `turboae/channels.py`
- **Notes**:
  - Includes an embedded CommPy variant: `turboae/commpy/`
  - See `turboae/README.md` for original repository usage and citations.

## 2) Sequential-RNN-Decoder (ICLR 2018)
- **Folder**: `Sequential-RNN-Decoder/`
- **What it is**: Research code for neural decoders (Viterbi-like / BCJR-like RNN decoders) and benchmark scripts for convolutional and turbo codes.
- **Key entry points / scripts**:
  - `Sequential-RNN-Decoder/conv_codes_benchmark.py` (convolutional-code BER/BLER benchmark)
  - `Sequential-RNN-Decoder/turbo_codes_benchmark.py` (turbo-code BER/BLER benchmark)
  - `Sequential-RNN-Decoder/conv_decoder.py` (training Viterbi-like RNN decoder)
  - `Sequential-RNN-Decoder/bcjr_rnn_train.py` (training BCJR-like RNN decoder)
  - `Sequential-RNN-Decoder/turbo_neural_decoder_train.py` / `turbo_neural_decoder_eval.py` (neural turbo decoder)
- **Notes**:
  - Includes a modified CommPy inside the repo: `Sequential-RNN-Decoder/commpy/`
  - See `Sequential-RNN-Decoder/README.md` for dependencies and run commands.

## 3) Feedback Code (feedback mechanisms)
- **Folder**: `feedback_code/`
- **What it is**: Scripts experimenting with communication systems using feedback (multiple variants/phases).
- **Examples of included scripts**:
  - `feedback_code/fb_0516_active.py`
  - `feedback_code/fb_2phase_delay.py`
  - `feedback_code/fb_3phase_nodelay_active.py`
- **Notes**:
  - See `feedback_code/README.md` (if present) for how the scripts are intended to be used.

---

## Not imported from GitHub (project-created files)
Examples of files that appear to be project glue/benchmarks/documentation (not part of the imported repos):
- `run_benchmark.py`
- `utils_communication.py`
- `setup.py`
- `report/` (LaTeX report)
- `Documentation/` (guides and project summary)
