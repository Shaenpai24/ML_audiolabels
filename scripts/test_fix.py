import sys, os
from collections import Counter
sys.path.insert(0, '.')
from src.pipeline import SpeakerPipeline, ensure_wav, predict_audio_file

pipe = SpeakerPipeline('models/speaker_pipeline.joblib')
mp3s = sorted([f for f in os.listdir('allother') if f.endswith('.mp3')])[:2]

for mp3_name in mp3s:
    mp3 = os.path.join('allother', mp3_name)
    wav = ensure_wav(mp3)
    ivs = predict_audio_file(pipe, wav)
    cnt = Counter([iv['label'] for iv in ivs])
    print(f"{mp3_name}: segments={len(ivs)}, t={cnt['t']}, s={cnt['s']}, o={cnt['o']}")
    # Show first few with professor
    prof_segs = [iv for iv in ivs if iv['label'] == 't']
    if prof_segs:
        print(f"  Professor samples: {prof_segs[:2]}")
