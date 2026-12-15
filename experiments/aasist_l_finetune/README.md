# Controlled AASIST-L fine-tuning experiment

This directory is an experiment-only runner. It starts from the pinned official
Clova AASIST-L checkpoint and writes new VoiceGuard experiment checkpoints only
under `runs/`. It never writes under `models/` and never creates or reads an
evaluation DataLoader during training.

The runner reuses the upstream AASIST model, dataset classes, protocol parsing,
fixed-length waveform preprocessing, optimizer utilities, and dev EER function.
Training is impossible without the explicit `--run` flag.

Validate paths and the source checkpoint without importing PyTorch or training:

```powershell
python experiments/aasist_l_finetune/train.py --validate-only
```

After manually provisioning the documented CUDA environment, the intentional
training command is:

```powershell
.\.venv\Scripts\python.exe experiments/aasist_l_finetune/train.py --config experiments/aasist_l_finetune/config.json --run
```

## B1 frequency-augmentation replication

`config_b1_freq_aug.json` defines B1 as an exact controlled replication of the
frozen B0 configuration (`config.json`), with the sole behavioral difference
`training.freq_aug: true`. During training, the existing upstream AASIST model
therefore enables its existing SincConv frequency-filter masking; no upstream or
production source is changed.

Validate B1 without importing PyTorch or starting training:

```powershell
..\.venv\Scripts\python.exe experiments/aasist_l_finetune/train.py --config experiments/aasist_l_finetune/config_b1_freq_aug.json --validate-only
```

## B2-LR lower-learning-rate replication

`config_b2_lr.json` defines B2-LR as an exact controlled replication of frozen
B0 (`config.json`), with the sole behavioral difference
`training.optimizer.base_lr: 5e-6`. Frequency augmentation remains disabled and
all data, checkpoint, optimizer, scheduler, model, and DEV-selection settings
remain those of B0.

Run the one-file held-out model-load/preprocessing smoke test:

```powershell
..\.venv\Scripts\python.exe experiments/aasist_l_finetune/evaluate.py --checkpoint experiments/aasist_l_finetune/runs/run_20260921T185346Z/checkpoints/best_dev.pt --config experiments/aasist_l_finetune/runs/run_20260921T185346Z/config.json --smoke-test
```

Full held-out evaluation requires the explicit `--run` flag. It writes only under
`runs/<run>/eval/` and never changes production weights or model metadata.

## Production-path compatibility evaluation

The benchmark runner uses upstream fixed 64,600-sample crop/repeat preprocessing.
`evaluate_production_path.py` instead calls the VoiceGuard production normalizer,
Silero VAD, quality gate, voiced-audio concatenation, and production AASIST-L
window aggregation (up to three windows). It reports coverage and EER only for
accepted samples; that EER is not comparable to the official fixed-window metric.

Run only the pinned one-item smoke test first:

```powershell
.\ml-service\.venv\Scripts\python.exe experiments/aasist_l_finetune/evaluate_production_path.py --checkpoint experiments/aasist_l_finetune/runs/run_20260921T185346Z/checkpoints/best_dev.pt --smoke-test
```

Full split processing requires an explicit `--run` and writes to the separate
`production_path_runs/` directory, never the completed benchmark run:

```powershell
.\ml-service\.venv\Scripts\python.exe experiments/aasist_l_finetune/evaluate_production_path.py --checkpoint experiments/aasist_l_finetune/runs/run_20260921T185346Z/checkpoints/best_dev.pt --split dev --run
.\ml-service\.venv\Scripts\python.exe experiments/aasist_l_finetune/evaluate_production_path.py --checkpoint experiments/aasist_l_finetune/runs/run_20260921T185346Z/checkpoints/best_dev.pt --split eval --run
```
