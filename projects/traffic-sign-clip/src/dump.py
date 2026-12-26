import json, csv, time, glob, sys
sys.path.insert(0, 'src')
for d in ['eval', 'eval_mly']:
    j = json.load(open(f'outputs/{d}/metrics.json'))
    print('##', d, j['split'])
    for m, r in j['results'].items():
        f1p = [float(x['f1']) for x in csv.DictReader(open(f'outputs/{d}/per_class_{m}.csv')) if int(x['support']) > 0]
        print(m, r['n'], round(r['top1'], 3), round(r['top5'], 3), round(r['macro_f1'], 3), 'F1present', round(sum(f1p) / len(f1p), 3),
              'caught', round(r['wrong_caught_by_threshold'], 3), 'flag', round(r['correct_but_flagged'], 3))
        print('  rob', ' '.join(f"{k}:{v['n']}:{v['top1']:.3f}" for k, v in r['robustness'].items()))
        if m == 'finetune':
            print('  conf', '; '.join(f"{c['true']}>{c['predicted']}:{c['count']}" for c in r['top_confusions'][:5]))
for d in ['eval_multi', 'eval_multi_yolo_conf01']:
    j = json.load(open(f'outputs/{d}/metrics.json'))
    for k, r in j.items():
        t = r['detection']
        print('##', d, k, r['images'], r['true_signs'], 'AP', round(t['AP50'], 3), 'P', round(t['precision'], 3), 'R', round(t['recall'], 3),
              'fb', round(t['false_boxes_per_photo'], 2), 'photo', round(r['per_photo_all_correct'], 3))
        print('  rb', ' '.join(f'{a}:{b:.2f}' for a, b in t['recall_by'].items()))
        print('  ps', ' '.join(f'{a}:{b:.2f}' for a, b in r['per_sign_accuracy'].items()))
from multisign import MultiSignExplainer
from PIL import Image
ex = MultiSignExplainer('yolo'); im = Image.open('demo.jpg').convert('RGB')
ex.explain(im)
t = time.time(); [ex.detector(im) for _ in range(10)]; td = (time.time() - t) / 10
from multisign import square_crop
crops = [square_crop(im, (10, 10, 60, 60))] * 3
t = time.time(); [ex.pred.probs(crops[:1]) for _ in range(10)]; tc = (time.time() - t) / 10
t = time.time(); [ex.pred.probs(crops) for _ in range(10)]; t3 = (time.time() - t) / 10
print(f'speed det {td*1000:.0f}ms clip1 {tc*1000:.0f}ms photo3 {(td+t3)*1000:.0f}ms')
