import os
import json

# data_root = 'PATH_TO_DATA'
data_root = '/home/zwj/SplatTalk/datasets/scannet/scanqa'
# feat_dir = 'EXTRACTED_FEAT_PATH'
feat_dir = '/home/zwj/SplatTalk/outputs/2026-02-18/22-04-16/scannet'

all_scenes = sorted(os.listdir(data_root))
# json_path = 'PATH_TO_LANGUAGE_ANNOTATION'
json_path = '/home/zwj/SplatTalk-LLaVA/data/qa/ScanQA_v1.0_val.json'


# mode = 'sqa3d'
mode = 'scanqa'
# json_save_path = 'OUTPUT_DIRECTORY'
json_save_path = '/home/zwj/SplatTalk-LLaVA/outputs/scanqa_results'


# model_path = 'finetuning/llava-onevision-google_siglip-so400m-patch14-384-Qwen_Qwen2-7B-Instruct-ov_lora-r16a64-full-gs_scanqa_sqa' # Finetuned model
model_path = '' # Zero-shot
# ntokens = 44
ntokens = 4


with open(json_path, 'r') as f:
    data = json.load(f)

all_scenes = sorted(set([d['scene_id'] for d in data]))

for scene in all_scenes[:]:
    if os.path.exists(f'{json_save_path}/{scene}.json'):
        print('Exists: ', scene)
        continue
    if len(model_path) > 0:
        os.system(f'python scripts/decoding_llm.py '
                f'--scene_dir {feat_dir}/{scene} ' 
                f'--scene_name {scene} --json_save_path {json_save_path} --language_feats_dir feat_dec_fs --json_path {json_path} '
                f'--model_path {model_path} --mode {mode} --ntokens {ntokens}')
    else:
        os.system(f'python scripts/decoding_llm.py '
            f'--scene_dir {feat_dir}/{scene} ' 
            f'--scene_name {scene} --json_save_path {json_save_path} --language_feats_dir feat_dec_fs --json_path {json_path} '
            f'--mode {mode} --ntokens {ntokens}')
