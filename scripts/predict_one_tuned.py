import argparse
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
    parser = argparse.ArgumentParser()
    parser.add_argument('mp3')
    parser.add_argument('--model', default='models/speaker_pipeline.joblib')
    parser.add_argument('--out-dir', default='outputs')
    args = parser.parse_args()

    pipe = SpeakerPipeline(args.model)
    wav_path = ensure_wav(args.mp3)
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

    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.mp3))[0]
    out_path = os.path.join(args.out_dir, base + '.TextGrid')
    write_textgrid(None, intervals, out_path)
    print(f'Wrote {out_path}')


if __name__ == '__main__':
    main()
