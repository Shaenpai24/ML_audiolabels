# Speaker labeling pipeline

Overview
- Production-style pipeline to train and apply a speaker classifier (Professor vs Student) using manual labels in Praat TextGrid files.

Key commands
- Train: `python -m src.main --train data/ --model-out models/speaker_lr.joblib`
- Predict: `python -m src.main --predict new_data/ --model models/speaker_lr.joblib --out-dir outputs/`

Notes
- Uses the project's `venv` virtual environment — do not create or activate `.venv`.
- Requirements are in `requirements.txt`. Numpy is pinned to `1.23.5` per request.
- Converted wav files and outputs are placed under `converted_wavs/` and `outputs/` respectively.
# ML_audiolabels
