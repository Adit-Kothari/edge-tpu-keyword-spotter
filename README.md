# Edge TPU Keyword Spotter: inference-time measurement

Measures how long each stage of Google's Coral keyword spotter takes on a **Coral USB Accelerator (Edge TPU)**, and compares Google's original code with a modified version that logs every inference to CSV.

This repository is based on [google-coral/project-keyword-spotter](https://github.com/google-coral/project-keyword-spotter) (Apache License 2.0, see `LICENSE`). Google's original README is kept as `README_google.md`. Every change to Google's files is marked in the code with `# [NEW]` or `# [CHANGED]`.

## Result in one line

Edge TPU `invoke()` takes **about 1.4–1.5 ms** per inference with both the original and the modified code. The whole compute path takes about 3.3 ms, under 1% of the ~330 ms the program waits for each new block of audio.

## What changed compared with Google's code

| File | Change |
|---|---|
| `model.py` | Per-stage timing (mic wait, resample, features, set_input, invoke, output); `--csv FILE` writes one row per inference; `--duration_s N` stops after N seconds; optional anti-aliased 48→16 kHz resampling (`--resample fir`); CPU / Edge TPU / alternating back-ends (`--device`); fix for a false command trigger (`labels[-1]` when nothing was detected) |
| `run_model.py` | Passes the new options; releases the interpreter before the Edge TPU delegate on exit (avoids a `0xC0000005` crash that left the USB stick unusable) |
| `run_hearing_snake.py` | Passes `--csv` and `--duration_s`; the game window closes when the time limit is reached |
| `check_setup.py` | New: checks Python, NumPy, tflite_runtime, the Edge TPU (timed test inferences) and the microphones |
| `tools/time_original.py` | New: times Google's **unmodified** code from outside and writes the same CSV columns |

## Where each stage runs

| Stage | Runs on |
|---|---|
| Microphone capture (PyAudio) | CPU |
| 48→16 kHz conversion (48 kHz input only) | CPU |
| Log-mel spectrogram (198 × 32, uint8) | CPU |
| Copy into the input tensor (`set_input`) | CPU |
| **Neural network (`interpreter.invoke()`)** | **Edge TPU** |
| Read and dequantize output, decide the command | CPU |

## Setup (Windows, tested)

Requirements: Coral USB Accelerator, Python **3.6–3.9**, the [Edge TPU runtime](https://github.com/google-coral/libedgetpu/releases/download/release-grouper/edgetpu_runtime_20221024.zip) (run `install.bat`).

```
python -m venv coral_env
coral_env\Scripts\activate
pip install --extra-index-url https://google-coral.github.io/py-repo/ pycoral~=2.0
pip install "numpy<2" pyaudio pygame
python check_setup.py
```

`tflite_runtime 2.5` needs NumPy 1.x. Run every script from this folder, because `config/` and `models/` are found by relative path. Only one program can use the Coral stick at a time.

## Running

```
# keyword spotter, 60 s, one CSV row per inference
python -u run_model.py --csv run1.csv --duration_s 60

# voice-controlled snake game, 90 s ("launch game", "move left/right/up/down")
python -u run_hearing_snake.py --csv game1.csv --duration_s 90

# Google's original code, timed from outside:
# copy tools/time_original.py into a clone of google-coral/project-keyword-spotter, then
python -u time_original.py --csv original1.csv --duration_s 60
```

### CSV columns

`timestamp, elapsed_s, inference, backend, warmup, mic_wait_ms, resample_ms, features_ms, set_input_ms, invoke_ms, output_ms, compute_ms, top1_label, top1_score, top2_label, top2_score, top3_label, top3_score, negative_score, heard, command_sent`

`warmup = 1` marks the first inference, which also loads the model onto the TPU and is excluded from the statistics. `heard` is the word the model recognised above its threshold; `command_sent` is the action sent to the game.

## Measured results (2 Dec 2026)

Same laptop, Coral USB Accelerator, model `voice_commands_v0.7_edgetpu.tflite`, 16 kHz input, `num_frames_hop = 33`. Warm-up excluded. Times in ms.

| File | Code | Program | Inferences | invoke median | invoke 95th pct | compute mean |
|---|---|---|---|---|---|---|
| `inference/new-code/run1.csv` | modified | keyword spotter, 60 s | 180 | 1.42 | 1.91 | 3.29 |
| `inference/original-code/original1.csv` | original | keyword spotter, 60 s | 179 | 1.46 | 2.24 | 3.42 |
| `inference/new-code/game1.csv` | modified | snake game, 90 s | 271 | 1.39 | 1.92 | 3.32 |
| `inference/original-code/original_90s.csv` | original | keyword spotter, 90 s | 271 | 1.49 | 2.43 | 3.51 |

- The medians differ by under 0.1 ms. Both versions call the same `interpreter.invoke()` on the same model, so the modified code measures inference time but does not change it.
- The original-code runs were made about 1.3 hours after the modified-code runs and show a longer slow tail (higher 95th percentile), which is consistent with changed laptop conditions rather than the code. Interleaving the two versions back to back would confirm this.
- The loop pace is set by audio, not compute: mic wait averaged about 326 ms in every run (33 frames × 10 ms hop).
