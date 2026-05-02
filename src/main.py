import argparse
import os
from pathlib import Path
from src.pipeline import (
    find_pairs, SpeakerPipeline, ensure_wav, write_textgrid, parse_textgrid,
    predict_audio_file
)
from joblib import dump, load
import numpy as np


def train(args):
    pairs = find_pairs(args.data)
    if not pairs:
        print('No training pairs found in', args.data)
        return
    pipe = SpeakerPipeline()
    X, y, meta = pipe.build_dataset(pairs)
    print('Training on', X.shape[0], 'segments')
    pipe.train(X, y, model_type='logreg')
    out_model = args.model_out or 'models/speaker_pipeline.joblib'
    os.makedirs(os.path.dirname(out_model) or '.', exist_ok=True)
    pipe.save(out_model)
    print('Saved model to', out_model)


def predict(args):
    model_path = args.model
    if not model_path or not os.path.exists(model_path):
        raise FileNotFoundError('Model not found: ' + str(model_path))
    data_dir = args.data
    pairs = find_pairs(data_dir)
    # if there are no paired TextGrids, fall back to listing mp3s and creating segments
    if not pairs:
        mp3s = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.lower().endswith('.mp3')]
        pairs = [(mp3, None) for mp3 in mp3s]
    pipe = SpeakerPipeline()
    pipe._load(model_path)
    out_dir = args.out_dir or 'outputs'
    os.makedirs(out_dir, exist_ok=True)
    for mp3, tg in pairs:
        wav = ensure_wav(mp3)
        if tg and os.path.exists(tg):
            intervals = parse_textgrid(tg)
        else:
            final = predict_audio_file(
                pipe,
                wav,
                energy_threshold=1e-5,
                min_duration=0.8,
                gap_threshold=0.3,
                vad_top_db=30,
                confidence_threshold=0.55,
                professor_similarity_threshold=0.76,
                professor_seed_confidence=0.7,
            )
        # write TextGrid
        base = os.path.splitext(os.path.basename(mp3))[0]
        out_path = os.path.join(out_dir, base + '.TextGrid')
        # if original TextGrid is missing, create new one from intervals
        if tg and os.path.exists(tg):
            write_textgrid(tg, final, out_path)
        else:
            # create a fresh TextGrid from intervals
            write_textgrid(None, final, out_path)
        print('Wrote', out_path)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd')
    tr = sub.add_parser('train')
    tr.add_argument('--data', required=True)
    tr.add_argument('--model-out', default='models/speaker_pipeline.joblib')

    pr = sub.add_parser('predict')
    pr.add_argument('--data', required=True)
    pr.add_argument('--model', required=True)
    pr.add_argument('--out-dir', default='outputs')

    args = parser.parse_args()
    if args.cmd == 'train':
        train(args)
    elif args.cmd == 'predict':
        predict(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
