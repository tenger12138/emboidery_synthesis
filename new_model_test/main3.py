import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import os
import time
from tqdm import tqdm
from PIL import Image
from diffusers import AutoencoderKL, UNet2DConditionModel, ControlNetModel, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class EmbroideryDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.pairs = [] # 存储 (content_path, embroidery_path, label)
       
        # 定义子文件夹名称到标签的字典
        self.stitch_dict = {'f': 0, 's': 1, 't': 2} # 可根据实际名称调整
       
        # 扫描子文件夹
        subdirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        for subdir in subdirs:
            # 从字典中查询标签
            if subdir in self.stitch_dict:
                label = self.stitch_dict[subdir]
            else:
                continue # 跳过无效文件夹
           
            content_dir = os.path.join(root_dir, subdir, 'c')
            embroidery_dir = os.path.join(root_dir, subdir, 'e')
           
            if not (os.path.exists(content_dir) and os.path.exists(embroidery_dir)):
                continue
           
            # 获取内容文件列表
            content_files = {f: os.path.join(content_dir, f) for f in os.listdir(content_dir) if f.endswith(('.png', '.jpg'))}
           
            # 匹配刺绣文件（假设文件名相同）
            for f in os.listdir(embroidery_dir):
                if f in content_files:
                    self.pairs.append((content_files[f], os.path.join(embroidery_dir, f), label))
   
    def __len__(self):
        return len(self.pairs)
   
    def __getitem__(self, idx):
        content_path, embroidery_path, label = self.pairs[idx]
        content_pil = Image.open(content_path).convert('RGB')
        embroidery_pil = Image.open(embroidery_path).convert('RGB')

        if self.transform:
            content_img = self.transform(content_pil)
            embroidery_img = self.transform(embroidery_pil)

        return content_img, embroidery_img, torch.tensor(label, dtype=torch.long)
    
class EmbroideryDifussionModel(nn.Module):
    def __init__(self, model_id="/home/u2024111270/emboidery_synthesis/diffusion_model/stable-diffusion-v1-5"):
        super().__init__()

        self.vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae")
        self.unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet")

        self.tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder")

        self.controlnet = ControlNetModel.from_unet(self.unet)

        self.noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

        self.num_classes = 3
        self.embed_dim = self.text_encoder.config.hidden_size
        self.max_length = self.tokenizer.model_max_length

        self.learnable_style_embeds = nn.Parameter(
            torch.randn(self.num_classes, self.max_length, self.embed_dim)
        )

        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)
        self.text_encoder.requires_grad_(False)

        self.controlnet.requires_grad_(True)
    
    @torch.no_grad()
    def _init_embeds_with_clip(self):

        prompts = [
            "high quality embroidery, flat stitch texture, macro photography, 4k",
            "high quality embroidery, satin stitch texture, macro photography, 4k",
            "high quality embroidery, tatami stitch texture, macro photography, 4k"
        ]
        inputs = self.tokenizer(
            prompts, padding="max_length", max_length=self.max_length,
            truncation=True, return_tensors="pt"
        ).to(device)

        initial_features = self.text_encoder(inputs.input_ids)[0]
        self.learnable_style_embeds.data.copy_(initial_features)
        print("Successfully initialized learnable embeddings with CLIP priors")

    def get_semantic_condition(self, label):

        return self.learnable_style_embeds[label]
    
    def train_step(self, content_img, label, target_img, optimizer):

        self.controlnet.train()
        optimizer.zero_grad()

        with torch.no_grad():
            target_img = (target_img * 2.0) - 1.0
            latents = self.vae.encode(target_img).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor
        
        noise = torch.randn_like(latents)
        B = latents.shape[0]

        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (B, ), device=device).long()

        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        encoder_hidden_states = self.get_semantic_condition(label)
        
        down_block_res_samples, mid_block_res_sample = self.controlnet(

            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond = content_img,
            return_dict=False
        )

        pred_noise = self.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            down_block_additional_residuals=down_block_res_samples,
            mid_block_additional_residual=mid_block_res_sample,
            return_dict=False
        )[0]

        loss = F.mse_loss(pred_noise, noise, reduction="mean")
        loss.backward()
        optimizer.step()

        return loss.item()
    
def train():

    print(f"Running on device: {device}")

    model = EmbroideryDifussionModel().to(device)
    model._init_embeds_with_clip()
    model.train()

    model_parameters = list(model.controlnet.parameters()) + [model.learnable_style_embeds]
    optimizer = torch.optim.Adam(model_parameters, lr=1e-4, betas=(0.9,0.999))

    root_dir = "/home/u2024111270/emboidery_synthesis/dataset"
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(p=0.5),
    ])
    dataset = EmbroideryDataset(root_dir, transform)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=4, pin_memory=True)

    start_epoch = 1
    end_epoch = 200

    print("Start training loop...")
    for epoch in range(start_epoch - 1, end_epoch):

        progress_bar = tqdm(enumerate(dataloader), total=len(dataloader),
                            desc=f"{epoch + 1:3d}/{end_epoch}")
        epoch_loss = 0
        for i, (content_img, style_img, label) in progress_bar:
            loss = model.train_step(content_img.to(device), label.to(device), style_img.to(device), optimizer)
            epoch_loss +=loss
        
        avg_epoch_loss = epoch_loss / len(dataloader)

        current_time = time.strftime("%H:%M:%S")
        print(f"[{current_time}] Epoch: {epoch + 1:3d}/{end_epoch} Loss: {avg_epoch_loss:.4f}")

        save_dir = "/home/u2024111270/emboidery_synthesis/training_results_difussion"
        if (epoch + 1) % 10 == 0:
            torch.save(model.controlnet.state_dict(), os.path.join(save_dir + "/models", f"controlnet_{epoch + 1}.pth"))
            torch.save(model.learnable_style_embeds.data, os.path.join(save_dir + "/models", f"learnable_style_embeds_{epoch + 1}.pth"))

    print("Training completed...")

if __name__ == "__main__":
    train()