import argparse
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.pipeline import (
    SpeakerPipeline,
    extract_wav_segment,
    ensure_wav,
    parse_textgrid,
    load_audio,
    write_textgrid,
)


def load_eval_items(data_dir: str) -> List[Tuple[str, str]]:
    items = []
    for name in sorted(os.listdir(data_dir)):
        if not name.lower().endswith('.mp3'):
            continue
        mp3_path = os.path.join(data_dir, name)
        tg_path = os.path.join(data_dir, os.path.splitext(name)[0] + '.TextGrid')
        if os.path.exists(tg_path):
            items.append((mp3_path, tg_path))
    return items


def build_cached_items(pipe: SpeakerPipeline, items: List[Tuple[str, str]]) -> List[Dict]:
    cached = []
    for mp3_path, tg_path in items:
        wav_path = ensure_wav(mp3_path)
        audio, sr = load_audio(wav_path)
        truth = parse_textgrid(tg_path)
        intervals = []
        for interval in truth:
            start = float(interval['start'])
            end = float(interval['end'])
            if end <= start:
                continue
            start_idx = max(0, int(round(start * sr)))
            end_idx = min(len(audio), int(round(end * sr)))
            segment = audio[start_idx:end_idx]
            energy = float(np.mean(np.square(segment))) if segment.size else 0.0
            emb = None
            if segment.size and energy >= 1e-12:
                emb = pipe.compute_embedding(segment)
            intervals.append(
                {
                    'start': start,
                    'end': end,
                    'truth_label': (interval.get('label') or 'o').strip().lower(),
                    'tier': interval.get('tier', 'segments'),
                    'energy': energy,
                    'embedding': emb,
                }
            )
        cached.append({'mp3_path': mp3_path, 'tg_path': tg_path, 'wav_path': wav_path, 'intervals': intervals})
    return cached


def score_setting(pipe: SpeakerPipeline, cached_items: List[Dict], out_root: str, params: Dict) -> Dict:
    setting_name = (
        f"e{params['energy_threshold']:.0e}"
        f"_c{params['confidence_threshold']:.2f}"
        f"_p{params['professor_similarity_threshold']:.2f}"
        f"_s{params['professor_seed_confidence']:.2f}"
    )
    setting_dir = os.path.join(out_root, setting_name)
    os.makedirs(setting_dir, exist_ok=True)

    y_true_all = []
    y_pred_all = []
    per_file = []

    for item in cached_items:
        mp3_path = item['mp3_path']
        truth = item['intervals']
        predicted = []

        # Predict directly on the annotated ground-truth intervals so we can tune label decisions
        # without VAD noise or boundary drift.
        prof_embeddings_hc = []
        prof_embeddings_all = []
        temp_rows = []
        for interval in truth:
            start = float(interval['start'])
            end = float(interval['end'])
            if end <= start:
                continue

            if interval['energy'] < params['energy_threshold'] * 0.1:
                pred_label = 'o'
                pred_conf = 1.0
                emb = None
            else:
                emb = interval['embedding']
                labels, confidences = pipe.predict(np.vstack([emb]))
                model_label = labels[0]
                pred_label = 't' if model_label == 'Professor' else 's'
                pred_conf = float(confidences[0])
                if pred_conf < params['confidence_threshold']:
                    pred_label = 'o'
                    pred_conf = 1.0

            temp_rows.append({'embedding': emb, 'label': pred_label, 'confidence': pred_conf})
            predicted.append({
                'start': start,
                'end': end,
                'label': pred_label,
                'confidence': pred_conf,
                'tier': interval.get('tier', 'segments'),
                'embedding': emb,
            })

        # Build professor centroid from the file's own predicted `t` labels.
        prof_embeddings_hc = [r['embedding'] for r in temp_rows if r['label'] == 't' and r['embedding'] is not None and r['confidence'] >= params['professor_seed_confidence']]
        prof_embeddings_all = [r['embedding'] for r in temp_rows if r['label'] == 't' and r['embedding'] is not None]
        prof_embeddings = prof_embeddings_hc if prof_embeddings_hc else prof_embeddings_all
        prof_centroid = None
        if prof_embeddings:
            prof_centroid = np.mean(np.vstack(prof_embeddings), axis=0)
            prof_centroid = prof_centroid / (np.linalg.norm(prof_centroid) + 1e-12)

        if prof_centroid is not None:
            for item in predicted:
                if item.get('label') != 't' and item.get('embedding') is not None:
                    sim = float(np.dot(item['embedding'], prof_centroid))
                    if sim > params['professor_similarity_threshold']:
                        item['label'] = 't'
                        item['confidence'] = max(float(item.get('confidence', 0.0)), 0.55)

        for item in predicted:
            item.pop('embedding', None)

        # write the predicted TextGrid to a separate folder
        out_path = os.path.join(setting_dir, os.path.splitext(os.path.basename(mp3_path))[0] + '.TextGrid')
        write_textgrid(None, predicted, out_path)

        true_labels = [iv['truth_label'] for iv in truth if float(iv['end']) > float(iv['start'])]
        pred_labels = [(iv.get('label') or 'o').strip().lower() for iv in predicted if float(iv['end']) > float(iv['start'])]

        y_true_all.extend(true_labels)
        y_pred_all.extend(pred_labels)

        file_acc = accuracy_score(true_labels, pred_labels) if true_labels else 0.0
        file_f1 = f1_score(true_labels, pred_labels, average='macro', labels=['t', 's', 'o'], zero_division=0)
        per_file.append((os.path.basename(mp3_path), file_acc, file_f1))

    overall_acc = accuracy_score(y_true_all, y_pred_all) if y_true_all else 0.0
    overall_f1 = f1_score(y_true_all, y_pred_all, average='macro', labels=['t', 's', 'o'], zero_division=0) if y_true_all else 0.0
    overall_weighted_f1 = f1_score(y_true_all, y_pred_all, average='weighted', labels=['t', 's', 'o'], zero_division=0) if y_true_all else 0.0
    cm = confusion_matrix(y_true_all, y_pred_all, labels=['t', 's', 'o']) if y_true_all else np.zeros((3, 3), dtype=int)

    return {
        'setting': setting_name,
        'params': params,
        'out_dir': setting_dir,
        'overall_acc': overall_acc,
        'overall_macro_f1': overall_f1,
        'overall_weighted_f1': overall_weighted_f1,
        'per_file': per_file,
        'confusion_matrix': cm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Grid-search prediction thresholds against labeled TextGrids.')
    parser.add_argument('--data', default='Sashank Work/')
    parser.add_argument('--model', default='models/speaker_pipeline.joblib')
    parser.add_argument('--out-root', default='tuning_outputs')
    parser.add_argument('--top-k', type=int, default=5)
    args = parser.parse_args()

    items = load_eval_items(args.data)
    if not items:
        raise FileNotFoundError(f'No paired MP3/TextGrid files found in {args.data!r}')

    pipe = SpeakerPipeline(args.model)
    cached_items = build_cached_items(pipe, items)

    settings = [
        {'energy_threshold': 1e-05, 'confidence_threshold': 0.55, 'professor_similarity_threshold': 0.76, 'professor_seed_confidence': 0.65},
        {'energy_threshold': 1e-05, 'confidence_threshold': 0.55, 'professor_similarity_threshold': 0.80, 'professor_seed_confidence': 0.70},
        {'energy_threshold': 1e-05, 'confidence_threshold': 0.60, 'professor_similarity_threshold': 0.80, 'professor_seed_confidence': 0.70},
        {'energy_threshold': 2e-05, 'confidence_threshold': 0.55, 'professor_similarity_threshold': 0.80, 'professor_seed_confidence': 0.70},
        {'energy_threshold': 2e-05, 'confidence_threshold': 0.60, 'professor_similarity_threshold': 0.80, 'professor_seed_confidence': 0.70},
        {'energy_threshold': 3e-05, 'confidence_threshold': 0.55, 'professor_similarity_threshold': 0.82, 'professor_seed_confidence': 0.70},
        {'energy_threshold': 3e-05, 'confidence_threshold': 0.60, 'professor_similarity_threshold': 0.82, 'professor_seed_confidence': 0.75},
        {'energy_threshold': 1e-05, 'confidence_threshold': 0.50, 'professor_similarity_threshold': 0.78, 'professor_seed_confidence': 0.65},
        {'energy_threshold': 2e-05, 'confidence_threshold': 0.50, 'professor_similarity_threshold': 0.78, 'professor_seed_confidence': 0.65},
        {'energy_threshold': 3e-05, 'confidence_threshold': 0.55, 'professor_similarity_threshold': 0.80, 'professor_seed_confidence': 0.65},
    ]

    results = []
    total = len(settings)
    for counter, setting in enumerate(settings, start=1):
        energy_threshold = setting['energy_threshold']
        confidence_threshold = setting['confidence_threshold']
        professor_similarity_threshold = setting['professor_similarity_threshold']
        professor_seed_confidence = setting['professor_seed_confidence']
        params = {
            'energy_threshold': energy_threshold,
            'min_duration': 0.8,
            'gap_threshold': 0.3,
            'vad_top_db': 30,
            'confidence_threshold': confidence_threshold,
            'professor_similarity_threshold': professor_similarity_threshold,
            'professor_seed_confidence': professor_seed_confidence,
        }
        print(f'[{counter}/{total}] scoring {params}')
        result = score_setting(pipe, cached_items, args.out_root, params)
        results.append(result)
        print(
            f"  acc={result['overall_acc']:.4f} macro_f1={result['overall_macro_f1']:.4f} "
            f"weighted_f1={result['overall_weighted_f1']:.4f} -> {result['setting']}"
        )

    results.sort(key=lambda item: (item['overall_weighted_f1'], item['overall_acc'], item['overall_macro_f1']), reverse=True)

    print('\nTop settings:')
    for rank, result in enumerate(results[: args.top_k], start=1):
        print(
            f"{rank}. {result['setting']} | weighted_f1={result['overall_weighted_f1']:.4f} "
            f"macro_f1={result['overall_macro_f1']:.4f} acc={result['overall_acc']:.4f}"
        )
        print(f"   output: {result['out_dir']}")
        print('   confusion matrix [t,s,o]:')
        print(result['confusion_matrix'])

    best = results[0]
    print('\nBest setting:')
    print(best['setting'])
    print(best['params'])
    print(f"Output directory: {best['out_dir']}")


if __name__ == '__main__':
    main()
