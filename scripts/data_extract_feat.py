from torch.utils.data import Dataset
from PIL import Image
import requests
from io import BytesIO
import torch
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN, IGNORE_INDEX
import os

class DataExtract(Dataset):
    def __init__(self, all_image_paths, image_processor, device='cuda', device_map='auto'):
        self.all_image_paths = all_image_paths
        self.image_processor = image_processor
        self.device = device
        self.device_map = device_map

    def load_image(self, image_file):
        if image_file.startswith('http') or image_file.startswith('https'):
            response = requests.get(image_file)
            if response.status_code == 200:
                image = Image.open(BytesIO(response.content)).convert('RGB')
            else:
                print('failed to load image')
        else:
            image = Image.open(image_file).convert('RGB')
        
        return image
    
    def get_image_tensor(self, image_list):
        image_tensor = [self.image_processor.preprocess(f, return_tensors='pt')['pixel_values'][0].half() for f in image_list]
        image_tensor = torch.stack(image_tensor)

        image_token = DEFAULT_IMAGE_TOKEN*len(image_tensor)

        return image_tensor.to(self.device), image_token
    
    def __getitem__(self, idx):
        image_file = self.all_image_paths[idx]
        image = self.load_image(image_file)
        image_tensor, _ = self.get_image_tensor([image])
        return image_tensor.squeeze(0), image_file
    
    def __len__(self):
        return len(self.all_image_paths)
    
class ScanNetData(DataExtract):
    def __init__(self, scene, scene_dir, image_processor, device='cuda', device_map='auto'):

        # s_dir = os.path.join(scene_dir, scene, 'processed_rgbd', 'color')
        s_dir = os.path.join(scene_dir, scene, 'color')

        all_images = sorted(os.listdir(s_dir))
        all_image_paths = []
        for img in all_images:
            img_path = os.path.join(s_dir, img)
            all_image_paths.append(img_path)
        self.all_image_paths = all_image_paths
        super().__init__(all_image_paths, image_processor, device, device_map)

class LerfData(DataExtract):
    def __init__(self, scene, scene_dir, image_processor, device='cuda', device_map='auto'):
        s_dir = os.path.join(scene_dir, scene, 'images')
        all_images = sorted(os.listdir(s_dir))
        all_image_paths = []
        for img in all_images:
            img_path = os.path.join(s_dir, img)
            all_image_paths.append(img_path)
        self.all_image_paths = all_image_paths
        super().__init__(all_image_paths, image_processor, device, device_map)

class Re10kData(DataExtract):
    def __init__(self, scene, scene_dir, image_processor, device='cuda', device_map='auto'):

        s_dir = os.path.join(scene_dir, scene)
        all_images = sorted(os.listdir(s_dir))
        all_image_paths = []
        for img in all_images:
            img_path = os.path.join(s_dir, img)
            all_image_paths.append(img_path)
        self.all_image_paths = all_image_paths
        super().__init__(all_image_paths, image_processor, device, device_map)
