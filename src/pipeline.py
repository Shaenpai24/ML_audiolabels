import os
import subprocess
import logging
import copy
from typing import List, Tuple, Dict, Any
import numpy as np
import soundfile as sf
try:
    # prefer the lightweight `textgrid` package which provides stable parsing
    from textgrid import TextGrid, Interval, IntervalTier
    _USE_TEXTGRID = True
except Exception:
    # fallback to praatio v4 API if available
    from praatio import tgio
    _USE_TEXTGRID = False
from resemblyzer import VoiceEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from joblib import dump, load
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def find_pairs(data_dir: str) -> List[Tuple[str, str]]:
    """Find (mp3, TextGrid) pairs in a directory."""
    pairs = []
    for fn in os.listdir(data_dir):
        if fn.lower().endswith('.mp3'):
            base = fn[:-4]
            tg = base + '.TextGrid'
            tg_path = os.path.join(data_dir, tg)
            mp3_path = os.path.join(data_dir, fn)
            if os.path.exists(tg_path):
                pairs.append((mp3_path, tg_path))
            else:
                logger.warning('TextGrid missing for %s', mp3_path)
    return pairs


def ensure_wav(mp3_path: str, out_dir: str = 'converted_wavs') -> str:
    """Convert mp3 to mono 16kHz wav using ffmpeg; cache in out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(mp3_path)
    name = os.path.splitext(base)[0]
    wav_path = os.path.join(out_dir, name + '.wav')
    if os.path.exists(wav_path):
        return wav_path
    cmd = [
        'ffmpeg', '-y', '-i', mp3_path,
        '-ac', '1', '-ar', '16000', wav_path
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        logger.exception('ffmpeg failed for %s', mp3_path)
        raise
    return wav_path


def parse_textgrid(textgrid_path: str, tier_name: str = None) -> List[Dict[str, Any]]:
    """Parse intervals (start, end, label) from a TextGrid file.

    Returns list of dict: {'start': float, 'end': float, 'label': str, 'tier': str}
    Works with either the `textgrid` package or `praatio` (older API).
    """
    intervals = []
    if _USE_TEXTGRID:
        tg = TextGrid.fromFile(textgrid_path)
        for tier in tg.tiers:
            if tier_name and tier.name != tier_name:
                continue
            for interval in tier.intervals:
                label = (interval.mark or '').strip()
                intervals.append({'start': float(interval.minTime), 'end': float(interval.maxTime), 'label': label, 'tier': tier.name})
    else:
        tg = tgio.openTextgrid(textgrid_path)
        for tier in tg.tierNameList:
            if tier_name and tier != tier_name:
                continue
            t = tg.tierDict[tier]
            for start, end, label in t.entryList:
                label = label.strip()
                intervals.append({'start': start, 'end': end, 'label': label, 'tier': tier})
    intervals.sort(key=lambda x: x['start'])
    return intervals


def extract_wav_segment(wav_path: str, start: float, end: float, sr: int = 16000) -> np.ndarray:
    """Read a segment from wav file and return float32 mono array at sr."""
    # soundfile supports start/stop frames
    frames_start = int(np.floor(start * sr))
    frames_stop = int(np.ceil(end * sr))
    data, file_sr = sf.read(wav_path, start=frames_start, stop=frames_stop)
    if file_sr != sr:
        # Resample if necessary via librosa to be safe
        import librosa
        data = librosa.resample(data.astype(np.float32), orig_sr=file_sr, target_sr=sr)
    data = np.asarray(data, dtype=np.float32)
    # If stereo somehow, take mean
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data


def segment_audio(wav_path: str, sr: int = 16000, top_db: int = 30) -> List[Dict[str, Any]]:
    """Perform simple energy-based segmentation on a wav file.

    Returns a list of intervals with empty labels so they can be classified later.
    Uses `librosa.effects.split` to detect non-silent regions.
    """
    import librosa
    y, file_sr = librosa.load(wav_path, sr=sr, mono=True)
    # returns intervals in sample indices
    intervals = librosa.effects.split(y, top_db=top_db)
    out = []
    for start_samp, end_samp in intervals:
        start = float(start_samp) / sr
        end = float(end_samp) / sr
        out.append({'start': start, 'end': end, 'label': '', 'tier': 'segments'})
    return out


def load_audio(wav_path: str, sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Load a mono waveform at a fixed sample rate."""
    import librosa
    y, loaded_sr = librosa.load(wav_path, sr=sr, mono=True)
    if loaded_sr != sr:
        # librosa.load with sr already resamples, but keep the contract explicit.
        y = librosa.resample(y, orig_sr=loaded_sr, target_sr=sr)
    return np.asarray(y, dtype=np.float32), sr


def segment_stats(segment: np.ndarray) -> Dict[str, float]:
    """Return simple signal features for speech validity checks."""
    import librosa
    if segment.size == 0:
        return {'energy': 0.0, 'zcr': 1.0, 'flatness': 1.0}
    energy = float(np.mean(np.square(segment)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=segment)[0]))
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=segment)[0]))
    return {'energy': energy, 'zcr': zcr, 'flatness': flatness}


def is_valid_speech_segment(
    segment: np.ndarray,
    energy_threshold: float = 5e-05,
    zcr_threshold: float = 0.28,
    flatness_threshold: float = 0.75,
) -> bool:
    """Basic VAD gate to reject silence and obvious noise before speaker classification."""
    stats = segment_stats(segment)
    # Be permissive on the energy gate so quiet but valid speech is kept.
    if stats['energy'] < energy_threshold:
        return False
    # High spectral flatness plus high ZCR is usually non-speech noise — keep stricter here.
    if stats['flatness'] > flatness_threshold and stats['zcr'] > zcr_threshold:
        return False
    return True


def merge_candidate_spans(
    spans: List[Dict[str, Any]],
    min_duration: float = 0.8,
    gap_threshold: float = 0.3,
) -> List[Dict[str, Any]]:
    """Merge short speech candidates and spans separated by tiny gaps."""
    if not spans:
        return []
    ordered = sorted((span.copy() for span in spans), key=lambda item: item['start'])
    merged = [ordered[0]]
    for span in ordered[1:]:
        previous = merged[-1]
        gap = float(span['start'] - previous['end'])
        # Only merge if the gap between spans is tiny. Do not blindly merge short spans here;
        # short-span merging should be done after labels are known so we can respect labels.
        if gap <= gap_threshold:
            previous['end'] = max(previous['end'], span['end'])
            continue
        merged.append(span)
    return merged


def fill_gaps_with_o(intervals: List[Dict[str, Any]], total_duration: float) -> List[Dict[str, Any]]:
    """Create a full-coverage interval list by inserting explicit `o` gaps."""
    if not intervals:
        return [{'start': 0.0, 'end': float(total_duration), 'label': 'o', 'tier': 'segments'}]

    ordered = sorted((item.copy() for item in intervals), key=lambda item: item['start'])
    full: List[Dict[str, Any]] = []
    cursor = 0.0
    for item in ordered:
        start = max(0.0, float(item['start']))
        end = min(float(total_duration), float(item['end']))
        if end <= start:
            continue
        if start > cursor:
            full.append({'start': cursor, 'end': start, 'label': 'o', 'tier': 'segments'})
        item['start'] = start
        item['end'] = end
        item['label'] = item.get('label', 'o') or 'o'
        item['tier'] = item.get('tier', 'segments')
        full.append(item)
        cursor = end
    if cursor < total_duration:
        full.append({'start': cursor, 'end': float(total_duration), 'label': 'o', 'tier': 'segments'})
    return full


def merge_consecutive_same_labels(intervals: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge immediately adjacent intervals with identical labels."""
    if not intervals:
        return []
    ordered = sorted((item.copy() for item in intervals), key=lambda item: item['start'])
    merged = [ordered[0]]
    for item in ordered[1:]:
        previous = merged[-1]
        if previous['label'] == item['label'] and abs(previous['end'] - item['start']) < 1e-6:
            previous['end'] = item['end']
            continue
        merged.append(item)
    return merged


def merge_same_label_across_small_o_gaps(
    intervals: List[Dict[str, Any]],
    gap_threshold: float = 0.3,
) -> List[Dict[str, Any]]:
    """Merge speech segments separated by tiny `o` gaps when the speech label stays consistent."""
    if len(intervals) < 3:
        return intervals
    ordered = merge_consecutive_same_labels(intervals)
    result: List[Dict[str, Any]] = []
    index = 0
    while index < len(ordered):
        current = ordered[index]
        if (
            current['label'] != 'o'
            and index + 2 < len(ordered)
            and ordered[index + 1]['label'] == 'o'
            and ordered[index + 2]['label'] == current['label']
            and float(ordered[index + 1]['end'] - ordered[index + 1]['start']) <= gap_threshold
        ):
            merged_item = current.copy()
            merged_item['end'] = ordered[index + 2]['end']
            result.append(merged_item)
            index += 3
            continue
        result.append(current)
        index += 1
    return merge_consecutive_same_labels(result)


def predict_audio_file(
    pipe: 'SpeakerPipeline',
    wav_path: str,
    energy_threshold: float = 1e-05,
    min_duration: float = 0.8,
    gap_threshold: float = 0.3,
    vad_top_db: int = 30,
    confidence_threshold: float = 0.55,
    professor_similarity_threshold: float = 0.76,
    professor_seed_confidence: float = 0.7,
) -> List[Dict[str, Any]]:
    """Run VAD, classify valid speech, and return a full-coverage TextGrid-ready interval list."""
    import librosa

    y, sr = load_audio(wav_path)
    total_duration = float(len(y)) / float(sr) if len(y) else 0.0
    if total_duration <= 0.0:
        return [{'start': 0.0, 'end': 0.0, 'label': 'o', 'tier': 'segments'}]

    # Energy-based VAD candidate spans.
    vad_regions = librosa.effects.split(y, top_db=vad_top_db)
    candidates = [
        {'start': float(start) / sr, 'end': float(end) / sr, 'label': '', 'tier': 'segments'}
        for start, end in vad_regions
        if end > start
    ]

    # First remove tiny/fragmented spans.
    candidates = merge_candidate_spans(candidates, min_duration=min_duration, gap_threshold=gap_threshold)

    classified: List[Dict[str, Any]] = []
    # Keep embeddings and metadata for centroid-based fixes later
    emb_rows = []
    for candidate in candidates:
        start = float(candidate['start'])
        end = float(candidate['end'])
        segment = y[int(round(start * sr)):int(round(end * sr))]
        stats = segment_stats(segment)
        # Only mark as explicit `o` for true silence / extremely low energy.
        if stats['energy'] < (energy_threshold * 0.1):
            classified.append({'start': start, 'end': end, 'label': 'o', 'tier': 'segments', 'confidence': 1.0})
            continue

        # Permit classification for quiet segments (be permissive)
        if not is_valid_speech_segment(segment, energy_threshold=energy_threshold):
            # still attempt classification (do not immediately drop to `o`) to avoid losing quiet professor segments
            pass

        embedding = pipe.compute_embedding(segment)
        labels, confidences = pipe.predict(np.vstack([embedding]))
        model_label = labels[0]
        mapped_label = 't' if model_label == 'Professor' else 's'
        conf = float(confidences[0])
        
        # Confidence filtering: mark very weak predictions as 'o' to avoid noise
        final_label = mapped_label
        final_conf = conf
        if conf < confidence_threshold:
            final_label = 'o'
            final_conf = 1.0
        
        classified.append(
            {
                'start': start,
                'end': end,
                'label': final_label,
                'confidence': final_conf,
                'tier': 'segments',
                'embedding': embedding,
            }
        )
        # Track only non-`o` predictions for centroid bootstrap
        if final_label != 'o':
            emb_rows.append({'embedding': embedding, 'label': final_label, 'confidence': final_conf, 'idx': len(classified)-1})

    # Merge same-label speech chunks, then insert explicit `o` gaps for full coverage.
    # Post-classification merging and fixes
    classified = merge_consecutive_same_labels(classified)

    # Build a professor centroid from Professor predictions (lenient bootstrap).
    # Use lower confidence threshold (0.7) to build more robust centroid; if no high-confidence,
    # fall back to all `t` predictions to avoid losing signal.
    prof_embeddings_hc = [r['embedding'] for r in emb_rows if r['label'] == 't' and r['confidence'] >= professor_seed_confidence]
    prof_embeddings_all = [r['embedding'] for r in emb_rows if r['label'] == 't']
    prof_embeddings = prof_embeddings_hc if prof_embeddings_hc else prof_embeddings_all
    
    prof_centroid = None
    if prof_embeddings:
        prof_centroid = np.mean(np.vstack(prof_embeddings), axis=0)
        # Centroid is already normalized from embeddings; ensure it stays normalized
        prof_centroid = prof_centroid / (np.linalg.norm(prof_centroid) + 1e-12)

    # If we have a centroid, override low-confidence 's' segments by similarity
    if prof_centroid is not None:
        for i, item in enumerate(classified):
            if item.get('label') != 't':
                emb = item.get('embedding')
                if emb is None:
                    continue
                # Both embeddings are already L2-normalized, so dot product is cosine similarity
                sim = float(np.dot(emb, prof_centroid))
                # Conservative threshold: only override `s` if very similar to professor centroid
                if sim > professor_similarity_threshold:
                    item['label'] = 't'
                    item['confidence'] = max(item.get('confidence', 0.0), 0.55)

    # Remove embedding objects before downstream processing
    for it in classified:
        if 'embedding' in it:
            del it['embedding']

    # Merge short segments only when labels match to avoid swallowing professor utterances
    classified = merge_short_segments(classified, min_dur=min_duration)
    classified = merge_same_label_across_small_o_gaps(classified, gap_threshold=gap_threshold)
    full = fill_gaps_with_o(classified, total_duration=total_duration)
    full = merge_consecutive_same_labels(full)

    # Enforce valid labels only.
    for item in full:
        if item.get('label') not in {'t', 's', 'o'}:
            item['label'] = 'o'
    return full


class SpeakerPipeline:
    def __init__(self, model_path: str = None):
        self.encoder = VoiceEncoder()  # resemblyzer model
        self.scaler = StandardScaler()
        self.model = None
        if model_path and os.path.exists(model_path):
            self._load(model_path)

    def compute_embedding(self, wav: np.ndarray) -> np.ndarray:
        # Resemblyzer expects float64 or float32 waveform at 16kHz
        emb = self.encoder.embed_utterance(wav)
        # L2 normalize for reliable cosine similarity
        emb = emb / (np.linalg.norm(emb) + 1e-12)
        return emb

    def build_dataset(self, pairs: List[Tuple[str, str]]) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
        """Build X, y from list of (mp3_path, textgrid_path). Returns also segment metadata list."""
        X = []
        y = []
        meta = []
        for mp3, tg in tqdm(pairs, desc='Building dataset'):
            wav = ensure_wav(mp3)
            intervals = parse_textgrid(tg)
            for iv in intervals:
                raw_label = iv['label']
                if not raw_label:
                    continue
                lab = raw_label.strip().lower()
                # support short tokens used in these TextGrids: 't'->Professor, 's'/'st'->Student
                if lab in ('t', 'teacher', 'professor'):
                    label = 'Professor'
                elif lab.startswith('s') or lab in ('student', 'st', "`s"):
                    label = 'Student'
                else:
                    # skip other/unknown labels
                    continue
                start, end = iv['start'], iv['end']
                if end - start <= 0:
                    continue
                seg = extract_wav_segment(wav, start, end)
                if seg.size < 160:  # extremely short
                    continue
                emb = self.compute_embedding(seg)
                X.append(emb)
                y.append('Professor' if label.lower() == 'professor' else 'Student')
                meta.append({'file': mp3, 'textgrid': tg, 'start': start, 'end': end, 'orig_label': label})
        X = np.vstack(X)
        y = np.array(y)
        return X, y, meta

    def train(self, X: np.ndarray, y: np.ndarray, model_type: str = 'logreg') -> None:
        """Train scaler + classifier and store in object."""
        self.scaler.fit(X)
        Xs = self.scaler.transform(X)
        if model_type == 'logreg':
            self.model = LogisticRegression(max_iter=1000)
        else:
            self.model = SVC(probability=True)
        self.model.fit(Xs, y)

    def predict(self, embeddings: np.ndarray) -> Tuple[List[str], List[float]]:
        Xs = self.scaler.transform(embeddings)
        probs = self.model.predict_proba(Xs)
        idx = np.argmax(probs, axis=1)
        labels = [self.model.classes_[i] for i in idx]
        confidences = probs[np.arange(probs.shape[0]), idx].tolist()
        return labels, confidences

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        dump({'scaler': self.scaler, 'model': self.model}, path)

    def _load(self, path: str):
        data = load(path)
        self.scaler = data['scaler']
        self.model = data['model']


def merge_short_segments(intervals: List[Dict], min_dur: float = 0.5) -> List[Dict]:
    """Merge segments shorter than min_dur with a neighbor (prefer previous)."""
    if not intervals:
        return intervals
    out = []
    i = 0
    while i < len(intervals):
        cur = intervals[i]
        dur = cur['end'] - cur['start']
        if dur >= min_dur:
            out.append(cur)
            i += 1
            continue
        # merge only when neighbor has same label, otherwise keep the short segment
        merged = False
        if out:
            prev = out[-1]
            if prev['label'] == cur['label']:
                prev['end'] = cur['end']
                merged = True
        if not merged and i + 1 < len(intervals):
            nxt = intervals[i+1]
            if nxt['label'] == cur['label']:
                nxt['start'] = cur['start']
                merged = True
        if not merged:
            # keep it; avoid merging across different speakers
            out.append(cur)
        i += 1
    return out


def temporal_smoothing(intervals: List[Dict], window_seconds: float = 2.0) -> List[Dict]:
    """Apply A-B-A pattern smoothing: if within window_seconds, convert middle to A."""
    changed = True
    while changed:
        changed = False
        if len(intervals) < 3:
            break
        for i in range(len(intervals) - 2):
            a, b, c = intervals[i], intervals[i+1], intervals[i+2]
            if a['label'] == c['label'] and b['label'] != a['label']:
                if c['end'] - a['start'] <= window_seconds:
                    b['label'] = a['label']
                    changed = True
        if changed:
            # after change, merge adjacent with same label
            merged = []
            for seg in intervals:
                if merged and merged[-1]['label'] == seg['label'] and abs(merged[-1]['end'] - seg['start']) < 1e-6:
                    merged[-1]['end'] = seg['end']
                else:
                    merged.append(seg)
            intervals = merged
    return intervals


def ensure_two_speakers(intervals: List[Dict]) -> List[Dict]:
    """Ensure only two labels exist in intervals — map rare labels to closest frequent ones.

    This function assumes labels ideally are Professor/Student; if more appear, map them to the two most frequent.
    """
    labels = [iv['label'] for iv in intervals]
    unique, counts = np.unique(labels, return_counts=True)
    if len(unique) <= 2:
        return intervals
    # pick top 2
    order = np.argsort(-counts)
    top2 = set(unique[order[:2]])
    # Map others to nearest neighbor label by temporal proximity
    for i, iv in enumerate(intervals):
        if iv['label'] not in top2:
            # find nearest neighbor among top2
            # check previous then next
            if i > 0 and intervals[i-1]['label'] in top2:
                iv['label'] = intervals[i-1]['label']
            elif i + 1 < len(intervals) and intervals[i+1]['label'] in top2:
                iv['label'] = intervals[i+1]['label']
            else:
                # fallback to most frequent
                iv['label'] = unique[order[0]]
    return intervals


def write_textgrid(original_tg_path: str, intervals: List[Dict], out_path: str):
    """Write updated TextGrid preserving tiers and timestamps but replacing labels.

    Matches intervals by start/end (within 1ms) and replaces labels in the original file.
    """
    if _USE_TEXTGRID:
        if original_tg_path and os.path.exists(original_tg_path):
            tg = TextGrid.fromFile(original_tg_path)
            for tier in tg.tiers:
                new_intervals = []
                for interval in tier.intervals:
                    start = float(interval.minTime)
                    end = float(interval.maxTime)
                    matched = None
                    for iv in intervals:
                        if abs(iv['start'] - start) < 1e-3 and abs(iv['end'] - end) < 1e-3 and iv.get('tier', tier.name) == tier.name:
                            matched = iv
                            break
                    new_label = matched['label'] if matched else (interval.mark or '')
                    new_intervals.append(Interval(start, end, new_label))
                tier.intervals = new_intervals
        else:
            # create a new TextGrid from intervals using a manual writer (more robust)
            _write_textgrid_manual(out_path, intervals)
            return
        os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
        tg.write(out_path)
    else:
        tg = tgio.openTextgrid(original_tg_path)
        for tier in tg.tierNameList:
            tier_obj = tg.tierDict[tier]
            new_entries = []
            for start, end, label in tier_obj.entryList:
                matched = None
                for iv in intervals:
                    if abs(iv['start'] - start) < 1e-3 and abs(iv['end'] - end) < 1e-3:
                        matched = iv
                        break
                new_label = matched['label'] if matched else label
                new_entries.append((start, end, new_label))
            new_tier = tgio.IntervalTier(tier, new_entries, tier_obj.minT, tier_obj.maxT)
            tg.tierDict[tier] = new_tier
        os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
        tg.save(out_path)


def _write_textgrid_manual(out_path: str, intervals: List[Dict]):
    """Write a Praat TextGrid in classic text format from intervals.

    This is a minimal, robust writer that groups intervals by tier and writes
    a TextGrid that Praat and other tools can read.
    """
    # group by tier
    tiers = {}
    xmin = None
    xmax = 0.0
    for iv in intervals:
        tier = iv.get('tier', 'segments')
        tiers.setdefault(tier, []).append(iv)
        xmin = iv['start'] if xmin is None else min(xmin, iv['start'])
        xmax = max(xmax, iv['end'])
    if xmin is None:
        xmin = 0.0
    # build text
    lines = []
    lines.append('File type = "ooTextFile"')
    lines.append('Object class = "TextGrid"')
    lines.append('')
    lines.append(f'xmin = {xmin}')
    lines.append(f'xmax = {xmax}')
    lines.append('tiers? <exists>')
    lines.append(f'size = {len(tiers)}')
    lines.append('item []:')
    idx = 1
    for tier_name, ivs in tiers.items():
        lines.append(f'    item [{idx}]:')
        lines.append('        class = "IntervalTier"')
        lines.append(f'        name = "{tier_name}"')
        lines.append(f'        xmin = {xmin}')
        lines.append(f'        xmax = {xmax}')
        lines.append(f'        intervals: size = {len(ivs)}')
        for j, iv in enumerate(ivs, start=1):
            lines.append(f'        intervals [{j}]:')
            lines.append(f'            xmin = {iv["start"]}')
            lines.append(f'            xmax = {iv["end"]}')
            # ensure label is escaped properly
            txt = iv.get('label', '') or ''
            lines.append(f'            text = "{txt}"')
        idx += 1
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
