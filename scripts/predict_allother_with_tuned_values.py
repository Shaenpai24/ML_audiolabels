import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.pipeline import SpeakerPipeline, ensure_wav, predict_audio_file, write_textgrid


ENERGY_THRESHOLD = 1e-05
CONFIDENCE_THRESHOLD = 0.55
PROFESSOR_SIMILARITY_THRESHOLD = 0.76
PROFESSOR_SEED_CONFIDENCE = 0.65
MIN_DURATION = 0.8
GAP_THRESHOLD = 0.3
VAD_TOP_DB = 30


def main() -> None:
    data_dir = 'allother'
    out_dir = 'outputs'
    model_path = 'models/speaker_pipeline.joblib'

    pipe = SpeakerPipeline(model_path)
    os.makedirs(out_dir, exist_ok=True)

    mp3s = sorted(
        os.path.join(data_dir, name)
        for name in os.listdir(data_dir)
        if name.lower().endswith('.mp3')
    )

    if not mp3s:
        raise FileNotFoundError(f'No mp3 files found in {data_dir!r}')

    for mp3_path in mp3s:
        wav_path = ensure_wav(mp3_path)
        intervals = predict_audio_file(
            pipe,
            wav_path,
            energy_threshold=ENERGY_THRESHOLD,
            min_duration=MIN_DURATION,
            gap_threshold=GAP_THRESHOLD,
            vad_top_db=VAD_TOP_DB,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            professor_similarity_threshold=PROFESSOR_SIMILARITY_THRESHOLD,
            professor_seed_confidence=PROFESSOR_SEED_CONFIDENCE,
        )
        base = os.path.splitext(os.path.basename(mp3_path))[0]
        out_path = os.path.join(out_dir, base + '.TextGrid')
        write_textgrid(None, intervals, out_path)
        print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()
