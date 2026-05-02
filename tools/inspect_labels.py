from src.pipeline import parse_textgrid
import os

p = 'Sashank Work'
for fn in sorted(os.listdir(p)):
    if fn.endswith('.TextGrid'):
        path = os.path.join(p, fn)
        ivs = parse_textgrid(path)
        labels = sorted(set([iv['label'] for iv in ivs]))
        print(fn, labels)
