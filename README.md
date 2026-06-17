# Learning Self-Supervised Spatial Representations via Soft Acoustic Contrastive Alignment (SAC_Alignment)

This repository contains the official implementation of the paper **"Learning Self-Supervised Spatial Representations via Soft Acoustic Contrastive Alignment"** by Yotam Silverman and Bracha Laufer-Goldshtein, accepted to **InterSpeech**.

Our work introduces the **Soft Acoustic Contrastive (SAC) loss**, a self-supervised framework for binaural audio that integrates spatial priors directly into the pre-training objective. By aligning the encoder's latent space geometry with physical properties (such as directionality and diffuseness) without relying on ground-truth labels, our physics-guided approach significantly outperforms reconstruction-only baselines on spatial parameter estimation tasks.

## Acknowledgements

This project was built upon the foundations of the [SAR-SSL](https://github.com/Audio-WestlakeU/SAR-SSL) repository. We extend our gratitude to Bing Yang and Xiaofei Li for their excellent work and open-source contribution in:
> **"Self-Supervised Learning of Spatial Acoustic Representation with Cross-Channel Signal Reconstruction and Multi-Channel Conformer"** (IEEE/ACM TASLP, 2024).

Our implementation builds upon the Multi-Channel Conformer architecture and the robust data generation pipeline established in SAR-SSL.

## Environment Setup

To run this repository, install the required dependencies into your Python environment. We recommend using Python 3.8:

```bash
# Create a virtual environment (optional but recommended)
conda create -n sac_alignment python=3.8
conda activate sac_alignment

# Install PyTorch and all required dependencies from requirements.txt
pip install -r requirements.txt
```

## Data Generation (Simulated Data)

To generate the simulated data required for training and evaluation, please follow the steps below:

### 1. Download Source Signals
Download the source signals from the [WSJ0 database](https://catalog.ldc.upenn.edu/LDC93S6A) and organize them into the following directory structure:

```text
.-SAC_Alignment
| .-code
| .-data
| .-exp
.-data
  .-SrcSig
  | .-wsj0
  |   .-dt
  |   .-et
  |   .-tr
```

### 2. Generate Simulated Room Impulse Responses (RIRs) and Microphone Signals
Navigate to the `data_generation` directory and run the following scripts to generate the simulated data:

**Pre-training Data:**
```bash
python gen_simu.py --mode sig --stage pretrain --data_num 50000 --src_dir ../../../data/SrcSig/wsj0 --save_to ../../data/MicSig/simu --gpus [0,1]
python gen_simu.py --mode sig --stage preval --data_num 4000 --src_dir ../../../data/SrcSig/wsj0 --save_to ../../data/MicSig/simu --gpus [0]
python gen_simu.py --mode sig --stage pretest --data_num 4000 --src_dir ../../../data/SrcSig/wsj0 --save_to ../../data/MicSig/simu --gpus [0]
```

**Test Instances:**
```bash
python gen_simu.py --mode sig --stage pretest_ins_T1000 --data_num 10 --room_sz_range [[5,10],[3,6],[2.5,3]] --T60_range [1.0,1.0] --snr_range [20,20] --src_dir ../../../data/SrcSig/wsj0 --save_to ../../data/MicSig/simu --gpus [0]
```

**Downstream Training Data:**
```bash
python gen_simu_certain_room.py --mode sig --stage train --room_num 1000 --sig_num_each_rir 2 --src_dir ../../../data/SrcSig/wsj0 --save_to ../../data/MicSig/simu_ds 
python gen_simu_certain_room.py --mode sig --stage val --room_num 20 --sig_num_each_rir 1 --src_dir ../../../data/SrcSig/wsj0 --save_to ../../data/MicSig/simu_ds 
python gen_simu_certain_room.py --mode sig --stage test --room_num 20 --sig_num_each_rir 4 --src_dir ../../../data/SrcSig/wsj0 --save_to ../../data/MicSig/simu_ds 
```

## Running the Model

To reproduce our state-of-the-art results using the combined CCSR + $\mathcal{L}_\textrm{SAC}$ method, you can run the entire pipeline using the `run_entire_flow.py` script. The default command is:

```bash
python run_entire_flow.py --num-train-samples 50000 --sac-loss --gen-metrics --sac-sigma 1 --sac-temperature 0.15
```

Runs pre-training with 50,000 samples using the combined CCSR + SAC loss, followed by downstream training and evaluation.

To run the standalone $\mathcal{L}_\textrm{SAC}$ ablation variant (without signal reconstruction), use the `--no-rec-loss` flag:

```bash
python run_entire_flow.py --num-train-samples 50000 --no-rec-loss --sac-loss --gen-metrics --sac-sigma 1 --sac-temperature 0.15
```

## Evaluation Protocol

Our script automatically handles the downstream parameter estimation evaluation. To reproduce the two protocols reported in Table 1 of the paper, append the `--ds-trainmode` flag to your command:

- **Full Fine-Tuning** (Default): Leave empty or add `--ds-trainmode finetune`.
- **Linear Evaluation** (Frozen Encoder): Add `--ds-trainmode lineareval`.

## Citation

If you find this code or our paper useful in your research, please consider citing:

```bibtex
@inproceedings{silverman2026sac,
  title={Learning Self-Supervised Spatial Representations via Soft Acoustic Contrastive Alignment},
  author={Silverman, Yotam and Laufer-Goldshtein, Bracha},
  booktitle={Interspeech},
  year={2026}
}
```

## License

This project is licensed under MIT - see the LICENSE file for details.
