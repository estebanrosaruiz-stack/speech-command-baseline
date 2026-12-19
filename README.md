# Speech command baseline

An offline, CPU-friendly keyword spotting experiment with six commands (go, stop, left, right, yes, no) and an unknown class. The objective is to establish a simple reproducible baseline before trying a neural audio model.

## Method

16 kHz mono WAV → centered 1-second clip → log-mel spectrogram → temporal pooling → standardization → multinomial logistic regression. The scaler is fitted only on training examples. Regularization is selected on validation macro-F1; the test set is evaluated once. The unknown class is sampled from non-target words, not background silence.

The project accepts the official [Speech Commands v0.02](https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz) dataset, using its distributed validation and testing lists rather than randomly splitting individual recordings. See [the dataset description](https://petewarden.com/2018/04/11/speech-commands-is-now-larger-and-cleaner/). Dataset files are not included.

## Reproduce

Python 3.10+ recommended. From this repository:

```bash
python -m venv .venv
# Activate it using your shell (e.g. source .venv/bin/activate)
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m kws.train --synthetic --out runs/smoke
```

The smoke run uses **synthetic tones**, not human speech; its scores only test functionality.

For the actual speech experiment, download and extract the public dataset (several GB of disk space required):

```bash
mkdir -p data/speech_commands
curl -L --fail -o data/speech_commands.tar.gz https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz
tar -xzf data/speech_commands.tar.gz -C data/speech_commands
```

Check that `validation_list.txt` and `testing_list.txt` are inside the extracted directory.

```bash
python -m kws.train --data data/speech_commands --limit 300 --out runs/speech
python -m kws.predict "$(find data/speech_commands/yes -name '*.wav' | head -n 1)" --model runs/speech/model.joblib
```

Training produces a model, JSON metrics and a labelled confusion matrix CSV. The limit controls maximum clips per label **per split**. Inference reports wall-clock time for audio loading, features and classification, excluding model load. Use only a trusted model saved by the training script.

## Limitations and next experiments

- This classifies a clip, not streaming audio; there is no voice activity detector.
- There is no separate silence class. The optional confidence rejection threshold is not calibrated.
- Coarse time pooling loses fine temporal detail. Compare it with a small CNN on log-mel frames.
- Validate latency over many recordings and report median/p95 rather than relying on one timing.
- The smoke-test results are not a speech accuracy claim. Run the public dataset to obtain actual results.

Initial implementation developed with AI assistance; review and reproduce the experiments before relying on its results.

The included `examples/metrics.json` and `examples/confusion.csv` are from a synthetic smoke run in Python 3.12 and scikit-learn 1.8. They explicitly do not measure speech recognition.
