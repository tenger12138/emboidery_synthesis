import numpy as np
import torch
from PIL import Image

def tensor2img(input_image,imtype=np.uint8):
    if not isinstance(input_image,np.ndarray):
        if isinstance(input_image,torch.Tensor):
            image_tensor=input_image.data
        else:
            return input_image
        image_numpy=image_tensor[0].cpu().float().numpy()
        if image_numpy.shape[0]==1:
            image_numpy=np.tile(image_numpy,(3,1,1))
        image_numpy=(np.transpose(image_numpy,(1,2,0))+1)/2.0*255.0
    else:
        image_numpy=input_image
    return image_numpy.astype(imtype)

def save_image(image_numpy,image_path):
    image_pil=Image.fromarray(image_numpy)
    image_pil.save(image_path)
