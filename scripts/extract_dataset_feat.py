import os
import json
import shutil

json_path = ''
# data_root = 'DATA_PATH'
data_root = '/home/zwj/SplatTalk/datasets/scannet/train'

root = data_root

def get_scene(data):
    try:
        scene_q = [d['scene_id'] for d in data]
    except:
        scene_q = data
    return set(scene_q)

start = 0
end = -1

if len(json_path) > 0:
    with open(json_path, 'r') as f:
        try:
            data = json.load(f)
        except:
            with open(json_path, 'r') as f:
                data = f.readlines()
                data = [d.split('\n')[0] for d in data]
else:
    data = os.listdir(data_root)

all_scenes = sorted(list(get_scene(data)))
num_all_scenes = len(all_scenes)
print(num_all_scenes)
if end == -1:
    end = num_all_scenes

errors = []
print(all_scenes)
for scene in all_scenes[start:end]:
    if os.path.exists(os.path.join(root, scene, 'language_feats_ov')):
        if len(os.listdir(os.path.join(root, scene, 'language_feats_ov'))) > 0:
            print('Existed: %s'%scene)
            continue
    print('Processing: %s'%scene)
    os.system('python scripts/extracting_img_feat.py --scene_dir %s --save_dir %s --scene_id %s'%(data_root, os.path.join(root, scene, 'language_feats_ov'), scene))
    
print(errors)
