import os
from diffusers import StableDiffusionPipeline

# 设置镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

model_id = "runwayml/stable-diffusion-v1-5"
save_path = "diffusion_model/stable-diffusion-v1-5"

# 下载完整 Pipeline 并保存到本地
pipe = StableDiffusionPipeline.from_pretrained(model_id, use_safetensors=True)
pipe.save_pretrained(save_path)

print(f"Model saved to {save_path}")