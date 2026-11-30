# Histopathology patch generation with denoising diffusion

ECE 285 Homework 3. This PyTorch implementation trains a time-conditioned U-Net on the Histopathology collection from the [assigned Kaggle dataset](https://www.kaggle.com/datasets/rushilprajapati/data-final). The models generate 128 × 128 RGB patches using 50 deterministic DDIM sampling steps. The study compares noise and velocity prediction under the same training budget.

## Reproduce the study

Use Python 3.11 or 3.12 and a CUDA-enabled PyTorch environment. Download the assigned dataset archive and supply its path to the preparation script. The evaluation downloads pretrained Inception weights on first use.

```sh
python -m pip install -r requirements.txt
python prepare.py /path/to/data-final.zip prepared
python check.py
python train.py --data prepared --output baseline_run --prediction-type epsilon --steps 20000
python train.py --data prepared --output training --prediction-type v --steps 20000
python study.py baseline --data prepared --baseline baseline_run --out evaluation
python study.py compare --data prepared --baseline baseline_run --training training --out evaluation
python generate.py baseline_run/ema_10000.pt generated.png
```

## Results

The group split contains 3,623 training, 519 validation and 1,037 test patches. Across three paired validation draws, noise and velocity prediction yielded pool3 FIDs of 173.97 and 81.51, color distances of 44.49 and 7.85, and texture distances of 1.69 and 2.64. Velocity exceeded the prespecified texture ceiling of 1.86. The retained noise checkpoint had test Ignite FID 0.0667 ± 0.0023, pool3 FID 154.68 ± 5.98 and Inception Score 3.414 ± 0.018. These are means and sample standard deviations over three generation seeds on the previously inspected test set.

## Implementation

- `diffusion.py` defines the U-Net, diffusion schedule, training targets and samplers.
- `prepare.py`, `train.py` and `generate.py` prepare the data, fit the denoiser and generate example patches.
- `evaluate.py`, `descriptors.py` and `study.py` measure image quality and run the paired comparison specified in `protocol.json`.
- `check.py` checks the model and sampler. `first_step.py`, `resolution.py` and `morphology.py` implement the supplementary diagnostics.
