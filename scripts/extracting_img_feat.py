import argparse
import os
import json
import torch

from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IGNORE_INDEX
from llava.conversation import conv_templates, SeparatorStyle
import data_extract_feat
from PIL import Image
import copy
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
torch.set_warn_always(False)

import multiprocessing as mp
mp.set_start_method("spawn", force=True)


parser = argparse.ArgumentParser(description='Downloads ScanNet public data release.')
parser.add_argument('--scene_dir', default='.',help='directory in which to download')
parser.add_argument('--json_path', default='.',help='directory in which to download')
parser.add_argument('--save_dir', default='.', help='directory in which to download')
parser.add_argument('--model_path', default='lmms-lab/llava-onevision-qwen2-7b-ov',help='directory in which to download')

parser.add_argument('--start', type=int, default=0,help='directory in which to download')
parser.add_argument('--end', type=int, default=-1,help='directory in which to download')
parser.add_argument('--scene_id', default='', help='directory in which to download')
parser.add_argument('--overried', action='store_true')




args = parser.parse_args()

scene_dir = args.scene_dir
json_path = args.json_path
save_dir = args.save_dir
model_path = args.model_path


model_name = get_model_name_from_path(model_path)

device = "cuda"
device_map = "auto"

os.makedirs(save_dir, exist_ok=True)
all_scenes = sorted(os.listdir(scene_dir))

def init_model(pretrained, model_name):
    tokenizer, model, image_processor, max_length = load_pretrained_model(pretrained, None, model_name, device_map=device_map, attn_implementation=None) # Add any other thing you want to pass in llava_model_args
    model.eval()
    model.tie_weights()
    return tokenizer, model, image_processor, max_length

def extract(model, image_tensor, before_projector=True):
    B = image_tensor.shape[0]
    if before_projector:
        image_feat = model.encode_images_before_projector(image_tensor).reshape(B,27,27,-1).permute(0,3,1,2)
    else:
        image_feat = model.encode_images(image_tensor).reshape(B, 27, 27, -1).permute(0,3,1,2)
        # import pdb; pdb.set_trace()
    return image_feat

def convert_scene_json():
    with open(json_path, 'r') as f:
        data = json.load(f)

    data_inv = {scene_id: id for id, scene_id in data.items()}
    return data_inv


def main():
    # try:
    #     torch.multiprocessing.set_start_method('spawn')
    # except:
    #     pass

    tokenizer, model, image_processor, max_length = init_model(model_path, model_name)
    try:
        data_inv = convert_scene_json()
    except:
        print('no scene json')
        data_inv = {scene: scene for scene in all_scenes}
    start = args.start
    end = args.end
    if end == -1:
        end = len(all_scenes)
    for scene in all_scenes[start:end]:
        if len(args.scene_id) > 0 and scene != args.scene_id:
            continue
        print('Processing scene %s, %s'%(scene, data_inv[scene]))
        out_path = os.path.join(save_dir, data_inv[scene] + '.pt')
        if not args.overried:
            if os.path.exists(out_path):
                print('Skipping: ', scene, data_inv[scene])
                continue
        all_feats = []

        data = data_extract_feat.ScanNetData(scene, scene_dir, image_processor)

        print(len(data))

        all_files = []
        dataloader = DataLoader(data, batch_size=1, num_workers=16, shuffle=False)
        with tqdm(dataloader) as pbar:

            for b, (img_tensor, img_file) in enumerate(pbar):

                file = img_file[0].split('/')[-1].split('.')[0]
                
                feat = extract(model, img_tensor, before_projector=False)
                all_files.append(file)
                all_feats.append(feat.detach().cpu())
                pbar.update(1)
        all_feats = torch.cat(all_feats, dim=0)
        torch.save(all_feats, out_path)
        import json
        print('Writing filelist to: ', os.path.join('/'.join(save_dir.split('/')[:-1]), 'filelist.json'))
        with open(os.path.join('/'.join(save_dir.split('/')[:-1]), 'filelist.json'), 'w') as f:
            json.dump(all_files, f, indent=4)

if __name__ == '__main__':
    main()
