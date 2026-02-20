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
import re
import dgl
import dgl.geometry

torch.set_warn_always(False)
import numpy as np
import gaussian_utils as gaussian_utils

from transformers import BitsAndBytesConfig  # 确保在文件顶部导入

parser = argparse.ArgumentParser(description='Downloads ScanNet public data release.')
parser.add_argument('--scene_dir', default='.',help='directory in which to download')
parser.add_argument('--model_base', default='lmms-lab/llava-onevision-qwen2-7b-ov',help='directory in which to download')



# parser.add_argument('--model_path', default='/u/anhthai/develop/LLaVA-OV-LoRA/finetuning/llava-onevision-google_siglip-so400m-patch14-384-Qwen_Qwen2-7B-Instruct-ov_lora-r16a64-full-gs',help='directory in which to download')
# parser.add_argument('--model_path', default='/u/anhthai/develop/LLaVA-OV-LoRA/finetuning/llava-onevision-google_siglip-so400m-patch14-384-Qwen_Qwen2-7B-Instruct-ov_lora-r16a64-full-gs_scanqa_sqa',help='directory in which to download')

parser.add_argument('--model_path', default='',help='directory in which to download')


parser.add_argument('--prompt', default='', help='directory in which to download')
parser.add_argument('--json_path', default='', help='directory in which to download')

parser.add_argument('--gt_feature_path', default='.',help='directory in which to download')
parser.add_argument('--scene_name', default='.',help='directory in which to download')
parser.add_argument('--json_save_path', default='', help='directory in which to download')
parser.add_argument('--language_feats_dir', default='', help='directory in which to download')
parser.add_argument('--mode', default='scanqa', help='directory in which to download')
parser.add_argument('--ntokens', default=44, type=int, help='directory in which to download')
parser.add_argument('--scanrefer', default=False, type=bool, help='directory in which to download')






args = parser.parse_args()

scene_dir = args.scene_dir
model_base = args.model_base
model_path = args.model_path

if len(model_path) == 0:
    model_path = model_base
    model_base = None

model_name = get_model_name_from_path(model_path)
print(model_name)
device = "cuda"
device_map = "auto"

all_scenes = sorted(os.listdir(scene_dir))
# all_scenes = ['teatime']



# def init_model(pretrained, model_name, finetune):
#     tokenizer, model, image_processor, max_length = load_pretrained_model(finetune, pretrained, model_name, device_map=device_map, attn_implementation=None) # Add any other thing you want to pass in llava_model_args
#     model.eval()
#     model.tie_weights()
#     return tokenizer, model, image_processor, max_length
# 修改后：显式加入 4-bit 量化
def init_model(pretrained, model_name, finetune):
    # 创建专门的量化配置
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    print(">>> 正在以 4-bit 模式加载模型...")  # 加入这行用于验证

    # 这里的参数不能再带 load_4bit，而是通过 quantization_config 传递
    tokenizer, model, image_processor, max_length = load_pretrained_model(
        finetune,
        pretrained,
        model_name,
        device_map=device_map,
        attn_implementation=None,
        quantization_config=quantization_config  # <--- 使用这个代替 load_4bit
    )
    model.eval()
    model.tie_weights()
    return tokenizer, model, image_processor, max_length

def get_input_ids(conv, tokenizer):
    prompt_question = conv.get_prompt()
    input_ids = tokenizer_image_token(prompt_question, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)

    return input_ids


def get_conv_mode(model_name):
    conv_mode = 'qwen_1_5'
    return conv_mode

def init_conv(conv_template, inp):
    conv = copy.deepcopy(conv_templates[conv_template])
    conv.append_message(conv.roles[0], inp)
    conv.append_message(conv.roles[1], None)
    return conv

def generate_response(model, input_ids, image_features, image_sizes, stop_str, tokenizer):
    with torch.inference_mode():
        
        # output_ids = model.generate_with_features(input_ids, None, image_features, \
        #                     image_sizes, do_sample=False, temperature=0.9, max_new_tokens=1024, use_cache=False)
        output_ids = model.generate_with_features(input_ids, None, image_features, \
                            image_sizes, do_sample=False, temperature=0.9, max_new_tokens=128, use_cache=True)
    
    outputs = tokenizer.decode(output_ids[0]).strip()[:-len(stop_str)]
    # 显存优化：手动清理
    del output_ids
    torch.cuda.empty_cache()
    return outputs

def get_data_by_scene(data, scene, mode='scanqa'):
    scene_q = [d for d in data if d['scene_id']== scene]
    scene_questions = [s['question'] for s in scene_q]
    scene_answers = {ind: s['answers'] for ind, s in enumerate(scene_q)}
    if mode == 'sqa':
        scene_situations = [s['situation'] for s in scene_q]
        ## merging sitation with question
        scene_questions = [situation + ' ' + question  for (situation, question) in zip(scene_situations, scene_questions)]


    return scene_q, scene_questions, scene_answers

def postprocess(outputs):
    outputs = outputs.replace(',', '')
    return outputs

def clean_answer(data):
    # -*- coding: utf-8 -*-
    data = data.lower()
    data = re.sub('[ ]+$' ,'', data)
    data = re.sub('^[ ]+' ,'', data)
    data = re.sub(' {2,}', ' ', data)

    data = re.sub('\.[ ]{2,}', '. ', data)
    data = re.sub('[^a-zA-Z0-9,\'\s\-:]+', '', data)
    data = re.sub('ç' ,'c', data)
    data = re.sub('’' ,'\'', data)
    data = re.sub(r'\bletf\b' ,'left', data)
    data = re.sub(r'\blet\b' ,'left', data)
    data = re.sub(r'\btehre\b' ,'there', data)
    data = re.sub(r'\brigth\b' ,'right', data)
    data = re.sub(r'\brght\b' ,'right', data)
    data = re.sub(r'\bbehine\b', 'behind', data)
    data = re.sub(r'\btv\b' ,'TV', data)
    data = re.sub(r'\bchai\b' ,'chair', data)
    data = re.sub(r'\bwasing\b' ,'washing', data)
    data = re.sub(r'\bwaslked\b' ,'walked', data)
    data = re.sub(r'\boclock\b' ,'o\'clock', data)
    data = re.sub(r'\bo\'[ ]+clock\b' ,'o\'clock', data)

    # digit to word, only for answer
    data = re.sub(r'\b0\b', 'zero', data)
    data = re.sub(r'\bnone\b', 'zero', data)
    data = re.sub(r'\b1\b', 'one', data)
    data = re.sub(r'\b2\b', 'two', data)
    data = re.sub(r'\b3\b', 'three', data)
    data = re.sub(r'\b4\b', 'four', data)
    data = re.sub(r'\b5\b', 'five', data)
    data = re.sub(r'\b6\b', 'six', data)
    data = re.sub(r'\b7\b', 'seven', data)
    data = re.sub(r'\b8\b', 'eight', data)
    data = re.sub(r'\b9\b', 'nine', data)
    data = re.sub(r'\b10\b', 'ten', data)
    data = re.sub(r'\b11\b', 'eleven', data)
    data = re.sub(r'\b12\b', 'twelve', data)
    data = re.sub(r'\b13\b', 'thirteen', data)
    data = re.sub(r'\b14\b', 'fourteen', data)
    data = re.sub(r'\b15\b', 'fifteen', data)
    data = re.sub(r'\b16\b', 'sixteen', data)
    data = re.sub(r'\b17\b', 'seventeen', data)
    data = re.sub(r'\b18\b', 'eighteen', data)
    data = re.sub(r'\b19\b', 'nineteen', data)
    data = re.sub(r'\b20\b', 'twenty', data)
    data = re.sub(r'\b23\b', 'twenty-three', data)

    # misc
    # no1, mat2, etc
    data = re.sub(r'\b([a-zA-Z]+)([0-9])\b' ,r'\g<1>', data)
    data = re.sub(r'\ba\b ([a-zA-Z]+)' ,r'\g<1>', data)
    data = re.sub(r'\ban\b ([a-zA-Z]+)' ,r'\g<1>', data)
    data = re.sub(r'\bthe\b ([a-zA-Z]+)' ,r'\g<1>', data)

    data = re.sub(r'\bbackwards\b', 'backward', data)

    return data

def get_features(scene, ov=False):
    scene_dir = os.path.join(args.scene_dir, args.language_feats_dir)

    
    torch.manual_seed(0)
    all_feature_paths = [f for f in sorted(os.listdir(scene_dir)) if f.endswith('.pt')]


    if len(all_feature_paths) == 1 or len(all_feature_paths) == 2:
        feature_path = os.path.join(scene_dir, all_feature_paths[0])
        image_features1 = torch.load(feature_path)
        if type(image_features1) is dict:
            image_features = image_features1['features'].half()

            xyz = image_features1['points']
            if type(xyz) == list:
                xyz = torch.cat(xyz, dim=0)
            image_features1['points'] = xyz
        else:
            image_features = image_features1
            xyz = torch.zeros(image_features.shape[0], 3).to(image_features.device)
        invalid = torch.logical_or(torch.isnan(image_features), torch.isinf(image_features))
        invalid = torch.unique(torch.where(invalid)[0])
        mask = torch.ones(len(image_features)).to(torch.bool)
        mask[invalid] = False
        image_features = image_features[mask]

        xyz = xyz[mask]

        # # 修改前
        # if len(image_features.shape) > 2:
        #
        #     ind = torch.randperm(len(image_features))[:44]
        #     image_features = image_features[ind]
        # 修改后
        if len(image_features.shape) > 2:
            # 使用传入的 args.ntokens 替代写死的 44
            ind = torch.randperm(len(image_features))[:args.ntokens]
            image_features = image_features[ind]
            print(f">>> [DEBUG] Cropped features to {len(image_features)} (Target: {args.ntokens})")

        if len(image_features.shape) == 2:
            print(len(image_features))
            print(len(image_features)//729)
            sample_gauss = min(args.ntokens, len(image_features)//729)

            ind = gaussian_utils.select_high_entropy_gaussians(image_features, sample_gauss*729)
            image_features = image_features[ind]

            xyz = xyz[ind]


            image_features = image_features.reshape(-1, 27, 27, 3584).permute(0,3,1,2)

            xyz = xyz.reshape(-1, 27, 27, 3).permute(0,3,1,2)

        #####
    else:
        all_image_features = []
        for feature_path in all_feature_paths:
            feature_path = os.path.join(scene_dir, feature_path)
            image_feature = torch.load(feature_path)

            ##################
            all_image_features.append(image_feature)
        # 修改前
        # image_features = torch.stack(all_image_features, dim=0)
        # print(image_features.shape)
        # ind = torch.randperm(len(image_features))[:44]
        #
        # image_features = image_features[ind]
        # 修改后
        image_features = torch.stack(all_image_features, dim=0)
        print(f">>> [DEBUG] Original shape: {image_features.shape}")
        # 同样改为 args.ntokens
        ind = torch.randperm(len(image_features))[:args.ntokens]
        image_features = image_features[ind]
        print(all_feature_paths[0])
    return image_features



def main():
    torch.manual_seed(0)

    tokenizer, model, image_processor, max_length = init_model(model_base, model_name, model_path)
    conv_template = get_conv_mode(model_name)


    if len(args.json_save_path) > 0:
        save_data = []
    
    gt_data = []
    image_sizes = [365, 494]

    if args.scanrefer:
        #### load mask proposals
        pass


    if len(args.json_path) > 0:
        path = args.json_path
        mode = args.mode

        with open(path, 'r') as f:
            conv_data = json.load(f)

        if args.scene_name == 'all':
            all_scenes = set([d['scene_id'] for d in conv_data])
            all_scenes = sorted(list(all_scenes))
        else:
            all_scenes = [args.scene_name]

        print(all_scenes)

        for scene_name in all_scenes:
            print(scene_name)

            image_features1 = get_features(scene_name)
            image_features = image_features1
            scene_q, scene_questions, scene_answers = get_data_by_scene(conv_data, scene_name, mode=mode)
            response = {}

            for sq_id, sq in enumerate(scene_questions):

                inp = (DEFAULT_IMAGE_TOKEN*image_features.shape[0]) + "\n" + sq


                conv = init_conv(conv_template, inp)
                input_ids = get_input_ids(conv, tokenizer)
                stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2


                outputs = generate_response(model, input_ids, image_features.half(), image_sizes, stop_str, tokenizer)
                outputs = postprocess(outputs)

                response[sq_id] = [outputs]
                print('Q: ', sq)
                print('A: ', outputs)
                print('Ref: ', scene_answers[sq_id])
                print('------------')
                if len(args.json_save_path) > 0:
                    # save_data[sq_id] = {'Q': sq, 'A': outputs, 'R': scene_answers[sq_id]}
                    save_data.append({'question_id': sq_id, 'text': outputs})
                    gt_data.append({'question_id': sq_id, 'text': scene_answers[sq_id]})


                torch.cuda.empty_cache()
            if len(args.json_save_path) > 0:
                os.makedirs(args.json_save_path, exist_ok=True)
                with open(os.path.join(args.json_save_path, scene_name + '.json'), 'w') as f:
                    json.dump(save_data, f, indent=4)

                with open(os.path.join(args.json_save_path, scene_name + '_gt.json'), 'w') as f:
                    json.dump(gt_data, f, indent=4)
        

    else:
        image_features = get_features(args.scene_name)


        inp = (DEFAULT_IMAGE_TOKEN*image_features.shape[0]) + "\n" + args.prompt
        conv = init_conv(conv_template, inp)
        input_ids = get_input_ids(conv, tokenizer)
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2

        outputs = generate_response(model, input_ids, image_features.half(), image_sizes, stop_str, tokenizer)
        print(outputs)

main()
