import json
import os
import numpy as np

response_dir = '/u/anhthai/develop/open-eqa/data/metrics/out_ov_msqa-metrics.json'
# response_dir = '/u/anhthai/develop/open-eqa/data/metrics/output_gaussian_full_100_e75_entropy_sampling_ftvqa_msqa-metrics.json'

json_path = '/projects/illinois/eng/cs/jrehg/users/anhthai/scannet/MSR3D_v1/scanqa/MSQA_scannet_test_v1.json'
# json_path = '/projects/illinois/eng/cs/jrehg/users/anhthai/scannet/open-eqa/scanqa/open-eqa-v0_scannet.json'

all_type_scores = {}
with open(json_path, 'r') as f:
    data = json.load(f)

keys =['counting', 'existence', 'attribute', 'spatial', 'nagivation']
files = sorted([f for f in os.listdir(response_dir)])
for file in files:
    scene = file.split('.')[0]
    data_scene = [d for d in data if d['scene_id'] == scene]
    with open(os.path.join(response_dir, file), 'r') as f:
        scores = json.load(f)
    types = [d['type'] for d in data_scene]
    scores = [v for k,v in scores.items()]
    for t,s in zip(types,scores):
        if 'counting' in t:
            t= 'counting'
        elif 'existence' in t:
            t = 'existence'
        elif 'attribute' in t:
            t = 'attribute'     
        elif 'spatial' in t:
            t = 'spatial'
        elif 'navigation' in t:
            t = 'nagivation'
        else:
            t= 'others'       
        if t in all_type_scores:
            all_type_scores[t].append(s)
        else:
            all_type_scores[t] = [s]

all_type_scores = {t: np.array(s) for t,s in all_type_scores.items()}
# import pdb; pdb.set_trace()
score_value = np.concatenate([v for k,v in all_type_scores.items()])
score_value = np.mean([100.0 * (np.clip(s, 1, 5) - 1) / 4  for s in score_value])
print(score_value)
all_type_scores = {t: 100.0 * (np.clip(s, 1, 5) - 1) / 4 for t,s in all_type_scores.items()}
all_type_scores = {t: np.mean(s) for t,s in all_type_scores.items()}
print(all_type_scores)

