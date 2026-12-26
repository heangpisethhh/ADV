import sys, glob
sys.path.insert(0, 'src')
from multisign import MultiSignExplainer, draw, summary_text
from PIL import Image
ex = MultiSignExplainer('yolo')
scored = []
for p in sorted(glob.glob('data/test_scenes/images/*.jpg')):
    r = ex.explain(Image.open(p))
    scored.append((len({x['sign']['slug'] for x in r if x['confident']}), len(r), p))
scored.sort(reverse=True)
for k, (n, m, p) in enumerate(scored[:3]):
    im = Image.open(p); r = ex.explain(im)
    draw(im, r).save(f'demo_{k + 1}_explained.jpg', quality=92)
    print(f'--- demo_{k + 1} ({p.split("/")[-1]}) ---'); print(summary_text(r))
