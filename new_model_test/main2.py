import torch
from torch import nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.utils as vutils
from PIL import Image
import os
from tqdm import tqdm
import time
from matplotlib import pyplot as plt
import numpy as np
from skimage import io, segmentation, graph, measure, morphology
from skimage.segmentation import quickshift
from scipy import ndimage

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
    
class LabelEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.label_embedding = nn.Embedding(num_embeddings=3, embedding_dim=512)
    
    def forward(self, label):
        return self.label_embedding(label)

class VGGEncoder(nn.Module):
    def __init__(self,):
        super().__init__()
        self.vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features

        # relu1_1, relu2_1, relu3_1, relu4_1, 对应1, 6, 11, 20
        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        self.slice3 = nn.Sequential()
        self.slice4 = nn.Sequential()
        for i in range(2): self.slice1.add_module(str(i), module=self.vgg[i])
        for i in range(2, 7): self.slice2.add_module(str(i), module=self.vgg[i])
        for i in range(7, 12): self.slice3.add_module(str(i), module=self.vgg[i])
        for i in range(12, 21): self.slice4.add_module(str(i), module=self.vgg[i])

        for param in self.parameters():
            param.requires_grad = False

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    
    def forward(self,x):
        x = (x - self.mean) /self.std

        h1 = self.slice1(x)
        h2 = self.slice2(h1)
        h3 = self.slice3(h2)
        h4 = self.slice4(h3)
        return h1, h2, h3, h4

class ResidualDecoder(nn.Module):
    def __init__(self, z_channels):
        super().__init__()

        self.relu = nn.ReLU()

        self.selfattention1 = SelfAttention(512)

        self.conv1 = nn.Conv2d(1024, 256, 3, 1, 1)
        self.norm256 = nn.InstanceNorm2d(256)
        self.upsample1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        self.transposeconv_1 = nn.ConvTranspose2d(256, 256, 4, 2, 1)
        self.conv2_1 = nn.Conv2d(256, 256, 3, 1, 1)
        self.adain2_1 = AdaIN(256, z_channels)
        self.pixelinjection2_1 = PixelInjection(256, z_channels)
        self.conv2_2 = nn.Conv2d(256, 256, 3, 1, 1)

        self.conv2_3 = nn.Conv2d(256, 256, 3, 1, 1)

        self.selfattention2 = SelfAttention(256)

        self.conv3_1 = nn.Conv2d(512, 128, 3, 1, 1)
        self.norm128 = nn.InstanceNorm2d(128)
        self.upsample3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        self.transposeconv_3 = nn.ConvTranspose2d(128, 128, 4, 2, 1)

        self.conv4 = nn.Conv2d(128, 128, 3, 1, 1)
        self.adain4 = AdaIN(128, z_channels)
        self.pixelinjection4 = PixelInjection(128, z_channels)

        self.selfattention3 = SelfAttention(128)

        self.conv5 = nn.Conv2d(256, 64, 3, 1, 1)
        self.norm64 = nn.InstanceNorm2d(64)
        self.upsample5 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        self.transposeconv_5 = nn.ConvTranspose2d(64, 64, 4, 2, 1)

        self.conv6 = nn.Conv2d(64, 64, 3, 1, 1)
        self.adain6 = AdaIN(64, z_channels)
        self.pixelinjection6 = PixelInjection(64, z_channels)

        self.conv7 = nn.Conv2d(64, 3, 3, 1, 1)

        self.output_act = nn.Tanh()
        self._init_last_layer()
    
    def _init_last_layer(self):
        '''
        初始化最后一层权重接近为0，使其学习恒等映射初始状态下。
        '''
        last_conv = self.conv7
        nn.init.normal_(last_conv.weight, mean=0, std=1e-4)
        nn.init.constant_(last_conv.bias, 0)
    
    def forward(self, x, content_feats, z):

        h1, h2, h3, h4 = content_feats

        # x = self.selfattention1(x)
        # x = self.relu(x)

        x = self.conv1(torch.cat([x, h4], dim=1))
        x = self.relu(x)
        
        x = self.transposeconv_1(x)
        # x = self.adain2_1(x, z)
        x = self.pixelinjection2_1(x, z)
        x = self.relu(x)

        x = self.conv2_2(x)
        x = self.norm256(x)
        x = self.relu(x)

        x = self.conv2_3(x)
        x = self.norm256(x)
        x = self.relu(x)

        # x = self.selfattention2(x)
        # x = self.norm256(x)
        # x = self.relu(x)

        x = self.conv3_1(torch.cat([x, h3], dim=1))
        x = self.norm128(x)
        x = self.relu(x)
        
        x = self.transposeconv_3(x)
        # x = self.adain4(x, z)
        x = self.pixelinjection4(x, z)
        x = self.relu(x)

        # x = self.selfattention3(x)
        # x = self.norm128(x)
        # x = self.relu(x)

        x = self.conv5(torch.cat([x, h2], dim=1))
        x = self.norm64(x)
        x = self.relu(x)
        
        x = self.transposeconv_5(x)
        # x = self.adain6(x, z)
        x = self.pixelinjection6(x, z)
        x = self.relu(x)

        x = self.conv7(x)

        x = self.output_act(x)

        return x

class PixelInjection(nn.Module):
    def __init__(self, content_channels, z_channels):
        super().__init__()

        self.conv = nn.Conv2d(content_channels + z_channels, content_channels, 1, 1, 0)
        self.norm = nn.InstanceNorm2d(content_channels)
    
    def forward(self, content_feat, z_feat):
        
        B, C, H, W = content_feat.size()
        z_feat = z_feat.unsqueeze(2).unsqueeze(3)
        z_feat = z_feat.expand(B, -1, H, W)

        out = self.conv(torch.cat([content_feat, z_feat], dim=1))
        out = self.norm(out)

        return out

class AdaIN(nn.Module):
    def __init__(self, content_channels, z_channels):
        super().__init__()
        
        self.norm = nn.InstanceNorm2d(content_channels, affine=False)
        self.fc_gamma = nn.Linear(z_channels, content_channels)
        self.fc_beta = nn.Linear(z_channels, content_channels)

    def forward(self, content_feat:torch.Tensor, label_z:torch.Tensor):
        
        B, C = label_z.size()
        gamma = self.fc_gamma(label_z).view(B, -1, 1, 1)
        beta = self.fc_beta(label_z).view(B, -1, 1, 1)

        return self.norm(content_feat) * gamma + beta
    
class SelfAttention(nn.Module):
    def __init__(self, content_channels):
        super().__init__()

        self.content_channels = content_channels
        self.Q = nn.Linear(content_channels, content_channels)
        self.K = nn.Linear(content_channels, content_channels)
        self.V = nn.Linear(content_channels, content_channels)

        self.flatten = nn.Flatten(start_dim=2)
    
    def forward(self, content_feat):

        B, C, H, W = content_feat.size()

        flat_conent_feat = self.flatten(content_feat).permute(0, 2, 1) # [B, H*W, C]

        q = self.Q(flat_conent_feat)
        k = self.K(flat_conent_feat).permute(0, 2, 1)
        v = self.V(flat_conent_feat)

        attention = F.softmax((q @ k) / (self.content_channels ** 0.5), dim=2) # [B, H*W, H*W]

        attention = attention @ v # [B, H*W, C]

        attention = attention.permute(0, 2, 1).view(B, C, H, W)

        return attention

class CrossAttention(nn.Module):
    def __init__(self, content_channels, z_channels):
        super().__init__()

        self.content_channels = content_channels
        self.Q = nn.Linear(content_channels, content_channels)
        self.K = nn.Linear(z_channels, content_channels)
        self.V = nn.Linear(z_channels, z_channels)

        self.flatten = nn.Flatten(start_dim=2)

    def forward(self, content_feat:torch.Tensor, z_feat:torch.Tensor):

        B, C, H, W = content_feat.size()

        flat_content_feat = self.flatten(content_feat).permute(0, 2, 1) # [B, H*W, C]
        q = self.Q(flat_content_feat)
        k = self.K(z_feat).unsqueeze(-1) # [B, C, 1]
        v = self.V(z_feat).unsqueeze(1) # [B, 1, C]

        attention = F.sigmoid(q @ k / (self.content_channels ** 0.5)) # [B, H*W, 1]

        attention = attention @ v # [B, H*W, C]

        attention = attention.permute(0, 2, 1).view(B, C, H, W)

        return attention

class NoiseInjection(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):

        B, C, H, W = x.size()
        noise = torch.randn(B, 1, H, W, device=x.device)
        return x + noise
    
class ResBlock(nn.Module):
    def __init__(self, content_channels, z_channels):
        super().__init__()

        self.conv1 = nn.Conv2d(content_channels, content_channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(content_channels, content_channels, 3, 1, 1)

        self.selfattention = SelfAttention(content_channels)

        self.noise_injection = NoiseInjection(content_channels)

        self.adain1 = AdaIN(content_channels, z_channels)
        self.pixelinjection1 = PixelInjection(content_channels, z_channels)
        self.adain2 = AdaIN(content_channels, z_channels)
        self.pixelinjection2 = PixelInjection(content_channels, z_channels)

        self.norm = nn.InstanceNorm2d(content_channels)
        self.relu = nn.ReLU()
    
    def forward(self, content_feat, z_feat):

        residual = content_feat
        x = self.noise_injection(content_feat)
        x = self.selfattention(x)
        x = self.norm(x)
        x = residual + x

        residual = x
        x = self.conv1(x)
        # x = self.adain1(x, z_feat)
        x = self.pixelinjection1(x, z_feat)
        x = self.relu(x)
        x = self.conv2(x)
        # x = self.adain2(x, z_feat)
        x = self.pixelinjection2(x, z_feat)

        return self.relu(residual + x)
    
class ResidualStyleNet(nn.Module):
    def __init__(self,):
        super().__init__()
        self.label_encoder = LabelEncoder()
        self.encoder = VGGEncoder()

        self.resblocks = nn.Sequential(*[ResBlock(512, 512) for _ in range(9)])
        self.decoder = ResidualDecoder(z_channels=512)
    
    def forward(self, content_img, style_img, label):

        z = self.label_encoder(label)
        content_feats = self.encoder(content_img)

        content_feat = content_feats[-1]

        res_feat = content_feat
        for i in range(len(self.resblocks)):
            res_feat = self.resblocks[i](res_feat, z)

        residual = self.decoder(res_feat, content_feats, z)

        out_raw = content_img + residual
        out_img = torch.clamp(out_raw, 0, 1)

        return out_img, residual
    
class Discriminator(nn.Module):
    def __init__(self,):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.ReLU(),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.InstanceNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.InstanceNorm2d(256),
            nn.ReLU(),

            nn.Conv2d(256, 512, 4, 1, 1),
            nn.InstanceNorm2d(512),
            nn.ReLU(),

            nn.Conv2d(512, 1, 4, 1, 1),
        )
    
    def forward(self, style_img):
        return self.net(style_img)
    
class MultiScaleDiscriminator(nn.Module):
    def __init__(self,):
        super().__init__()

        self.discriminator_1 = Discriminator()

        self.discriminator_quarter = Discriminator()

        self.downsample = nn.AvgPool2d(4, 4, 0)
    
    def forward(self, x):

        out_1 = self.discriminator_1(x)

        x_downsampled = self.downsample(x)

        out_quarter = self.discriminator_quarter(x_downsampled)

        return out_1, out_quarter
    
class StyleLoss(nn.Module):
    def __init__(self,):
        super().__init__()

        self.flatten = nn.Flatten(start_dim=2)

    def get_gram_matrix(self, feat):

        (B, C, H, W) = feat.size()
        flat_feat = self.flatten(feat) # [B, C, H*W]

        # [B, C, H*W] @ [B, H*W, C] -> [B, C, C]
        gram = torch.bmm(flat_feat, flat_feat.permute(0, 2, 1))

        return gram / (C * H * W)

    def forward(self, pred_feats, real_feats):

        loss = 0
        for pred_feat, real_feat in zip(pred_feats, real_feats):

            gram_pred_feat = self.get_gram_matrix(pred_feat)
            gram_real_feat = self.get_gram_matrix(real_feat)

            loss += F.mse_loss(gram_pred_feat, gram_real_feat)

        return loss

class VGGPerceptualFeats(nn.Module):
    def __init__(self,):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
        self.blocks = nn.ModuleList([
            vgg[:4],
            vgg[4:9],
            vgg[9:14],
            vgg[14:23],
        ]).eval()

        for p in self.parameters():
            p.requires_grad_(False)

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, img):

        img = (img - self.mean) / self.std

        feats = []
        feat  = img

        for block in self.blocks:

            feat = block(feat)
            feats.append(feat)

        return feats
    
vgg_perceptual_feats = VGGPerceptualFeats().to(device)

def _calculate_reconstruction_loss(pred_img, real_img):

    return F.l1_loss(pred_img, real_img)

style_loss = StyleLoss().to(device)

def _calculate_style_loss(pred_feats, real_feats):

    loss = 0
    for pred_feat, real_feat in zip(pred_feats, real_feats):
        loss += F.l1_loss(pred_feat, real_feat)
    return loss

def _calculate_adversial_loss(pred_1, pred_quarter, target_is_real):

    loss = 0.0

    if target_is_real:
        target_1 = torch.ones_like(pred_1)
        target_quarter = torch.ones_like(pred_quarter)
        
    else:
        target_1 = torch.zeros_like(pred_1)
        target_quarter = torch.zeros_like(pred_quarter)
    
    loss += F.mse_loss(pred_1, target_1)
    loss += F.mse_loss(pred_quarter, target_quarter)

    return loss / 2

def compute_gradient_penalty(discriminator:Discriminator, real_img:torch.Tensor, fake_img:torch.Tensor):

    B = real_img.size(0)

    epsilon = torch.rand((B, 1, 1, 1), device="cuda")

    interpaloted_img = epsilon * real_img + (1 - epsilon) * fake_img
    interpaloted_img.requires_grad_(True)

    pred_interpaloted = discriminator(interpaloted_img)

    grad = torch.autograd.grad(
        outputs=pred_interpaloted,
        inputs=interpaloted_img,
        grad_outputs=torch.ones_like(pred_interpaloted),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    grad = grad.view(B, -1)

    grad_norm = torch.sqrt(torch.sum(grad ** 2, dim=1) + 1e-12)

    gradient_penalty = ((grad_norm - 1) ** 2).mean()

    return gradient_penalty

def train_step_wo_discriminator(model:ResidualStyleNet, label, optimizer_model:torch.optim.Adam, content_batch, style_batch, args):

    out_img, residual = model(content_batch, style_batch, label)

    # update generator

    optimizer_model.zero_grad()

    pred_feats = vgg_perceptual_feats(out_img)
    real_feats = vgg_perceptual_feats(style_batch)

    generator_recon_loss = args['lambda_recon'] * _calculate_reconstruction_loss(out_img, style_batch)
    generator_style_loss = args['lambda_style'] * _calculate_style_loss(pred_feats, real_feats)
    generator_loss = generator_recon_loss + generator_style_loss 

    generator_loss.backward()

    optimizer_model.step()

    return generator_loss.item(), generator_recon_loss.item(), generator_style_loss.item()

def train_step(model:ResidualStyleNet, multiscale_discriminator:MultiScaleDiscriminator, label, optimizer_model:torch.optim.RMSprop, optimizer_discriminator:torch.optim.RMSprop, content_batch, style_batch, args):

    n_critic = 5
    out_img, residual = model(content_batch, style_batch, label)

    # update discriminator
    optimizer_discriminator.zero_grad()

    pred_fake_1, pred_fake_quarter = multiscale_discriminator(out_img.detach())
    pred_real_1, pred_real_quarter = multiscale_discriminator(style_batch)

    # gradient_penalty = compute_gradient_penalty(discriminator, style_batch, out_img.detach())

    discriminator_adversial_loss = (_calculate_adversial_loss(pred_fake_1, pred_fake_quarter, False) +\
                                _calculate_adversial_loss(pred_real_1, pred_real_quarter, True)) / 2
    # discriminator_gp_loss = args['lambda_gp'] * gradient_penalty
    discriminator_loss = discriminator_adversial_loss 

    discriminator_loss.backward()
    optimizer_discriminator.step()

    # update generator

    optimizer_model.zero_grad()

    for param in multiscale_discriminator.parameters():
        param.requires_grad_ = False

    pred_fake_1, pred_fake_quarter = multiscale_discriminator(out_img)

    pred_feats = vgg_perceptual_feats(out_img)
    real_feats = vgg_perceptual_feats(style_batch)

    generator_recon_loss = args['lambda_recon'] * _calculate_reconstruction_loss(out_img, style_batch)
    generator_style_loss = args['lambda_style'] * _calculate_style_loss(pred_feats, real_feats)
    generator_adversial_loss = _calculate_adversial_loss(pred_fake_1, pred_fake_quarter, True)
    generator_loss = generator_recon_loss + generator_style_loss + generator_adversial_loss 

    generator_loss.backward()

    for param in multiscale_discriminator.parameters():
        param.requires_grad_ = True

    optimizer_model.step()

    return discriminator_loss.item(), discriminator_adversial_loss.item(), generator_loss.item(), generator_recon_loss.item(), generator_style_loss.item(), generator_adversial_loss.item()

def pre_train():

    print(f"Running on device: {device}")

    model = ResidualStyleNet().to(device)

    model.train()

    model_parameters = list(model.label_encoder.parameters()) + list(model.resblocks.parameters()) + list(model.decoder.parameters())
    optimizer_model = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.5, 0.9))

    args = {
        'lambda_recon': 20.0,
        'lambda_style': 1.0,
    }

    training_history={
        'recon': [],
    }

    root_dir = "D:\Workspace\emboidery_synthesis\dataset"
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(p=0.5),
    ])
    dataset = EmbroideryDataset(root_dir, transform)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=4, pin_memory=True)

    start_epoch = 1
    num_epochs = 50
    
    print("Start training loop...")
    for epoch in range(start_epoch - 1, num_epochs):
        
        epoch_generator_loss = 0
        epoch_generator_recon_loss = 0
        epoch_generator_style_loss = 0

        progress_bar = tqdm(enumerate(dataloader), total=len(dataloader),
                            desc=f"Epoch: {epoch+1:3d}/{num_epochs}")

        for i, (content_img, style_img, label) in progress_bar:
            generator_loss, generator_recon_loss, generator_style_loss = train_step_wo_discriminator(model, label.to(device), optimizer_model, content_img.to(device), style_img.to(device), args)

            # epoch_discriminator_gp_loss += discriminator_gp_loss
            epoch_generator_loss += generator_loss
            epoch_generator_recon_loss += generator_recon_loss
            epoch_generator_style_loss += generator_style_loss

        avg_epoch_generator_loss = epoch_generator_loss / len(dataloader)
        avg_epoch_generator_recon_loss = epoch_generator_recon_loss / len(dataloader)
        avg_epoch_generator_style_loss = epoch_generator_style_loss / len(dataloader)

        training_history['recon'].append(avg_epoch_generator_recon_loss)

        current_time = time.strftime("%H:%M:%S")
        print(f"[{current_time}] Epoch: {epoch+1:3d}/{num_epochs} generator_loss: {avg_epoch_generator_loss:.4f} recon_loss: {avg_epoch_generator_recon_loss:.4f} style_loss: {avg_epoch_generator_style_loss:.4f}")

        save_model_dir = "training_results/models"
        if (epoch + 1) % 10 == 0:
            
            torch.save(model.label_encoder.state_dict(), os.path.join(save_model_dir, f"label_encoder_{epoch+1}.pth"))
            torch.save(model.resblocks.state_dict(), os.path.join(save_model_dir, f"resblocks_{epoch+1}.pth"))
            torch.save(model.decoder.state_dict(), os.path.join(save_model_dir, f"decoder_{epoch+1}.pth"))

            print(f"Model saved to {save_model_dir} at epoch {epoch+1}")

            # 保存训练样本
            content_img, style_img, label = next(iter(dataloader))

            output, residual = model(content_img.to(device), style_img.to(device), label.to(device))

            residual = (residual + 1) / 2

            sample_img = torch.cat([
                content_img.cpu(),
                output.cpu(),
                residual.cpu(),
                style_img.cpu(),
            ], dim=3)

            save_sample_dir = "training_results/samples"
            save_path = os.path.join(save_sample_dir, f"sample_{epoch+1}.png")
            vutils.save_image(sample_img, save_path, nrow=1, padding=10, pad_value=1)
            print(f"Sample saved to {save_sample_dir} at epoch {epoch+1}")

            plot_losses(training_history)

    print("Training completed...")
    plot_losses(training_history)

def train():

    print(f"Running on device: {device}")

    model = ResidualStyleNet().to(device)
    mutiscale_discriminator = MultiScaleDiscriminator().to(device)

    model.train()
    model.encoder.eval()

    model_parameters = list(model.label_encoder.parameters()) + list(model.resblocks.parameters()) + list(model.decoder.parameters())
    optimizer_model = torch.optim.Adam(model_parameters, lr=1e-4, betas=(0.5, 0.9))
    optimizer_discriminator = torch.optim.Adam(mutiscale_discriminator.parameters(), lr=1e-4, betas=(0.5, 0.9))

    args = {
        'lambda_recon': 20.0,
        'lambda_style': 1.0,
        'lambda_adversial': 1.0,
    }

    training_history={
        'recon': [],
    }

    root_dir = "D:\Workspace\emboidery_synthesis\dataset"
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(p=0.5),
    ])
    dataset = EmbroideryDataset(root_dir, transform)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=4, pin_memory=True)

    start_epoch = 1
    num_epochs = 200
    
    print("Start training loop...")
    for epoch in range(start_epoch - 1, num_epochs):
        
        epoch_discriminator_loss = 0
        epoch_discriminator_adversial_loss = 0
        epoch_generator_loss = 0
        epoch_generator_recon_loss = 0
        epoch_generator_style_loss = 0
        epoch_generator_adversial_loss = 0

        progress_bar = tqdm(enumerate(dataloader), total=len(dataloader),
                            desc=f"Epoch: {epoch+1:3d}/{num_epochs}")

        for i, (content_img, style_img, label) in progress_bar:
            discriminator_loss, discriminator_adversial_loss, generator_loss, generator_recon_loss, generator_style_loss, generator_adversial_loss = train_step(model, mutiscale_discriminator, label.to(device), optimizer_model, optimizer_discriminator, content_img.to(device), style_img.to(device), args)

            epoch_discriminator_loss += discriminator_loss
            epoch_discriminator_adversial_loss += discriminator_adversial_loss
            # epoch_discriminator_gp_loss += discriminator_gp_loss
            epoch_generator_loss += generator_loss
            epoch_generator_recon_loss += generator_recon_loss
            epoch_generator_style_loss += generator_style_loss
            epoch_generator_adversial_loss += generator_adversial_loss

        avg_epoch_discriminator_loss = epoch_discriminator_loss / len(dataloader)
        # avg_epoch_discriminator_gp_loss = epoch_discriminator_gp_loss / len(dataloader)
        avg_epoch_discriminator_adversial_loss = epoch_discriminator_adversial_loss / len(dataloader)
        avg_epoch_generator_loss = epoch_generator_loss / len(dataloader)
        avg_epoch_generator_recon_loss = epoch_generator_recon_loss / len(dataloader)
        avg_epoch_generator_style_loss = epoch_generator_style_loss / len(dataloader)
        avg_epoch_generator_adversial_loss = epoch_generator_adversial_loss / len(dataloader)

        training_history['recon'].append(avg_epoch_generator_recon_loss)

        current_time = time.strftime("%H:%M:%S")
        print(f"[{current_time}] Epoch: {epoch+1:3d}/{num_epochs} discriminator_loss: {avg_epoch_discriminator_loss:.4f} discriminator_adversial_loss: {avg_epoch_discriminator_adversial_loss:.4f}")
        print(f"generator_loss: {avg_epoch_generator_loss:.4f} recon_loss: {avg_epoch_generator_recon_loss:.4f} style_loss: {avg_epoch_generator_style_loss:.4f} generator_adversial_loss: {avg_epoch_generator_adversial_loss:.4f}")

        save_model_dir = "training_results/models"
        if (epoch + 1) % 10 == 0:

            torch.save(model.label_encoder.state_dict(), os.path.join(save_model_dir, f"label_encoder_{epoch+1}.pth"))
            torch.save(model.resblocks.state_dict(), os.path.join(save_model_dir, f"resblocks_{epoch+1}.pth"))
            torch.save(model.decoder.state_dict(), os.path.join(save_model_dir, f"decoder_{epoch+1}.pth"))

            print(f"Model saved to {save_model_dir} at epoch {epoch+1}")

            # 保存训练样本
            content_img, style_img, label = next(iter(dataloader))

            output, residual = model(content_img.to(device), style_img.to(device), label.to(device))

            residual = (residual + 1) / 2

            sample_img = torch.cat([
                content_img.cpu(),
                output.cpu(),
                residual.cpu(),
                style_img.cpu(),
            ], dim=3)

            save_sample_dir = "training_results/samples"
            save_path = os.path.join(save_sample_dir, f"sample_{epoch+1}.png")
            vutils.save_image(sample_img, save_path, nrow=1, padding=10, pad_value=1)
            print(f"Sample saved to {save_sample_dir} at epoch {epoch+1}")

            plot_losses(training_history)

    print("Training completed...")
    plot_losses(training_history)

class UnionFind:
    def __init__(self, labels):
        
        self.parent = {label: label for label in labels}
    
    def find(self, i):

        if self.parent[i] == i:
            return i
        
        self.parent[i] = self.find(self.parent[i])

        return self.parent[i]

    def union(self, i, j):

        root_i = self.find(i)
        root_j = self.find(j)

        if root_i != root_j:

            self.parent[i] = root_j

def absorb_small_regions(img, labels, area_threshold=50):

    regions = measure.regionprops(labels)
    area_dict = {prop.label: prop.area for prop in regions}

    g = graph.rag_mean_color(img, labels)

    label_mapping = {label: label for label in np.unique(labels)}

    unique_labels = np.unique(labels)

    dsu = UnionFind(unique_labels)

    small_labels = [label for label, area in area_dict.items() if area < area_threshold]

    for small_label in small_labels:
        if small_label not in g:
            continue
        
        neighbors = list(g.neighbors(small_label))

        min_weight = float('inf')
        best_neighbor = None

        for neighbor in neighbors:
            weight = g[small_label][neighbor]['weight']
            if weight < min_weight:
                min_weight = weight
                best_neighbor = neighbor

        if best_neighbor is not None:

            dsu.union(small_label, best_neighbor)
    
    max_label = max(np.unique(labels))

    lut = np.arange(max_label + 1)
    for label in unique_labels:
        lut[label] = dsu.find(label)
    
    new_segments = lut[labels]

    return new_segments

def segment_quick_shift(path):

    img = io.imread(path)
    # img = color.gray2rgb(img_gray)
    image_name = os.path.basename(path)

    segments = quickshift(img, kernel_size=3, max_dist=6, ratio=1.0)
    print(f"quick shift extracted {len(np.unique(segments))} regions")

    g = graph.rag_mean_color(img, segments)

    new_segments = graph.cut_threshold(segments, g, thresh=10)

    print(f"after first merged has {len(np.unique(new_segments))} regions")

    new_2_segments = absorb_small_regions(img, new_segments, area_threshold=50)
    print(f"after second merged has {len(np.unique(new_2_segments))} regions")
    print()

    out = segmentation.mark_boundaries(img, segments, color=(255, 255, 0))
    new_out = segmentation.mark_boundaries(img, new_segments, color=(255, 255, 0))
    new_new_out = segmentation.mark_boundaries(img, new_2_segments, color=(255, 255, 0))

    save_out = (out * 255).astype(np.uint8)
    save_new_out = (new_out * 255).astype(np.uint8)
    save_new_new_out = (new_new_out * 255).astype(np.uint8)

    io.imsave(f"quick_shift_result{image_name}", save_out)
    io.imsave(f"first_merged_result{image_name}", save_new_out)
    io.imsave(f"second_merged_result{image_name}", save_new_new_out)

    return new_2_segments

def classify_regions_by_erosion(label_img, small_r=3, big_r=10):

    r_small = morphology.disk(small_r)
    r_big = morphology.disk(big_r)

    unique_labels = np.unique(label_img)

    slices = ndimage.find_objects(label_img + 1)

    classification = {}

    for label in unique_labels:
        
        roi_slice = slices[label]
        
        mask = (label_img[roi_slice] == label).astype(np.uint8)

        eroded_small = ndimage.binary_erosion(mask, r_small)
        eroded_big = ndimage.binary_erosion(mask, r_big)

        if not np.any(eroded_small):
            classification[label] = 1
        
        elif not np.any(eroded_big):
            classification[label] = 2
        
        else:
            classification[label] = 3
    
    return classification

def inference(load_epoch="190"):
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    model = ResidualStyleNet().to(device)
    model.eval()
    model.label_encoder.load_state_dict(torch.load(f"training_results/models/label_encoder_{load_epoch}.pth"))
    model.resblocks.load_state_dict(torch.load(f"training_results/models/resblocks_{load_epoch}.pth"))
    model.decoder.load_state_dict(torch.load(f"training_results/models/decoder_{load_epoch}.pth"))

    input_dir = "test_dataset"
    images = [f for f in os.listdir(input_dir)]

    transform = transforms.ToTensor()

    style_image = Image.open(r"D:\Workspace\emboidery_synthesis\dataset\s\e\00008.png").convert("RGB")
    style_image = transform(style_image)
    style_image = style_image.unsqueeze(0).to(device)

    label_0 = torch.tensor(0, dtype=torch.long).unsqueeze(0).to(device)
    label_1 = torch.tensor(1, dtype=torch.long).unsqueeze(0).to(device)
    label_2 = torch.tensor(2, dtype=torch.long).unsqueeze(0).to(device)

    print("Start inference...")
    for image_name in images:
        path = os.path.join(input_dir, image_name)

        segment_result = segment_quick_shift(path)
        classify_result = classify_regions_by_erosion(segment_result, small_r=3, big_r=7)

        classified_img = np.zeros_like(segment_result)

        for label, type_id in classify_result.items():
            classified_img[segment_result == label] = type_id
        
        mask_0 = (classified_img == 1).astype(np.uint8)
        mask_1 = (classified_img == 2).astype(np.uint8)
        mask_2 = (classified_img == 3).astype(np.uint8)

        PIL_content_image = Image.open(path).convert("RGB")
        gray_content_image = Image.open(path).convert("L")
        gray_content_image = np.array(gray_content_image)

        background_mask = (gray_content_image != 255).astype(np.uint8)

        mask_0 = mask_0 * background_mask
        mask_1 = mask_1 * background_mask
        mask_2 = mask_2 * background_mask

        mask_0 = np.expand_dims(mask_0, axis=0)
        mask_1 = np.expand_dims(mask_1, axis=0)
        mask_2 = np.expand_dims(mask_2, axis=0)

        io.imsave(f"mask_0_{image_name}", mask_0 * 255)
        io.imsave(f"mask_1_{image_name}", mask_1 * 255)
        io.imsave(f"mask_2_{image_name}", mask_2 * 255)

        # target_size = (768, 768)
        # new_img = Image.new('RGB', target_size, (255, 255, 255))
        # x = (target_size[0] - PIL_content_image.width) // 2
        # y = (target_size[1] - PIL_content_image.height) // 2
        # new_img.paste(PIL_content_image, (x, y))

        content_image = transform(PIL_content_image)
        
        content_image_0 = content_image * mask_0
        content_image_1 = content_image * mask_1
        content_image_2 = content_image * mask_2

        zero_mask_0 = (content_image_0.sum(dim=0) == 0)
        content_image_0[:, zero_mask_0] = 1
        zero_mask_1 = (content_image_1.sum(dim=0) == 0)
        content_image_1[:, zero_mask_1] = 1
        zero_mask_2 = (content_image_2.sum(dim=0) == 0)
        content_image_2[:, zero_mask_2] = 1

        content_image_0 = content_image_0.unsqueeze(0).to(device)
        content_image_1 = content_image_1.unsqueeze(0).to(device)
        content_image_2 = content_image_2.unsqueeze(0).to(device)
        content_image = content_image.unsqueeze(0).to(device)

        with torch.no_grad():
            output_0, residual_0 = model(content_image_0, style_image, label_0)
            output_1, residual_1 = model(content_image_1, style_image, label_1)
            output_2, residual_2 = model(content_image_2, style_image, label_2)

            output_no_mask_0, residual_no_mask_0 = model(content_image, style_image, label_0)
            output_no_mask_1, residual_no_mask_1 = model(content_image, style_image, label_1)
            output_no_mask_2, residual_no_mask_2 = model(content_image, style_image, label_2)

        final_output = output_0.cpu() * mask_0 + output_1.cpu() * mask_1 + output_2.cpu() * mask_2
        final_output = final_output.squeeze(0)
        zero_mask_final = (final_output.sum(dim=0) == 0)
        final_output[:, zero_mask_final] = 1

        content_image_0 = transforms.ToPILImage()(content_image_0.squeeze(0))
        content_image_1 = transforms.ToPILImage()(content_image_1.squeeze(0))
        content_image_2 = transforms.ToPILImage()(content_image_2.squeeze(0))
        content_image = transforms.ToPILImage()(content_image.squeeze(0))

        output_0 = transforms.ToPILImage()(output_0.squeeze(0))
        output_1 = transforms.ToPILImage()(output_1.squeeze(0))
        output_2 = transforms.ToPILImage()(output_2.squeeze(0))

        output_no_mask_0 = transforms.ToPILImage()(output_no_mask_0.squeeze(0))
        output_no_mask_1 = transforms.ToPILImage()(output_no_mask_1.squeeze(0))
        output_no_mask_2 = transforms.ToPILImage()(output_no_mask_2.squeeze(0))

        final_output = transforms.ToPILImage()(final_output.squeeze(0))

        residual_0 = (residual_0 + 1) / 2
        residual_0 = transforms.ToPILImage()(residual_0.squeeze(0))
        residual_1 = (residual_1 + 1) / 2
        residual_1 = transforms.ToPILImage()(residual_1.squeeze(0))
        residual_2 = (residual_2 + 1) / 2
        residual_2 = transforms.ToPILImage()(residual_2.squeeze(0))

        residual_no_mask_0 = (residual_no_mask_0 + 1) / 2
        residual_no_mask_0 = transforms.ToPILImage()(residual_no_mask_0.squeeze(0))
        residual_no_mask_1 = (residual_no_mask_1 + 1) / 2
        residual_no_mask_1 = transforms.ToPILImage()(residual_no_mask_1.squeeze(0))
        residual_no_mask_2 = (residual_no_mask_2 + 1) / 2
        residual_no_mask_2 = transforms.ToPILImage()(residual_no_mask_2.squeeze(0))

        width, height = output_0.size
        comparison_0 = Image.new('RGB', (width * 3, height))
        comparison_0.paste(content_image_0, (0, 0))
        comparison_0.paste(output_0, (width, 0))
        comparison_0.paste(residual_0, (width * 2, 0))

        width, height = output_1.size
        comparison_1 = Image.new('RGB', (width * 3, height))
        comparison_1.paste(content_image_1, (0, 0))
        comparison_1.paste(output_1, (width, 0))
        comparison_1.paste(residual_1, (width * 2, 0))

        width, height = output_2.size
        comparison_2 = Image.new('RGB', (width * 3, height))
        comparison_2.paste(content_image_2, (0, 0))
        comparison_2.paste(output_2, (width, 0))
        comparison_2.paste(residual_2, (width * 2, 0))

        width, height = output_no_mask_0.size
        comparison_no_mask_0 = Image.new('RGB', (width * 3, height))
        comparison_no_mask_0.paste(content_image, (0, 0))
        comparison_no_mask_0.paste(output_no_mask_0, (width, 0))
        comparison_no_mask_0.paste(residual_no_mask_0, (width * 2, 0))

        width, height = output_no_mask_1.size
        comparison_no_mask_1 = Image.new('RGB', (width * 3, height))
        comparison_no_mask_1.paste(content_image, (0, 0))
        comparison_no_mask_1.paste(output_no_mask_1, (width, 0))
        comparison_no_mask_1.paste(residual_no_mask_1, (width * 2, 0))

        width, height = output_no_mask_2.size
        comparison_no_mask_2 = Image.new('RGB', (width * 3, height))
        comparison_no_mask_2.paste(content_image, (0, 0))
        comparison_no_mask_2.paste(output_no_mask_2, (width, 0))
        comparison_no_mask_2.paste(residual_no_mask_2, (width * 2, 0))

        output_dir = "inference_results"
        save_path = os.path.join(output_dir, f"mask_0_{load_epoch}_epoch_{image_name}")
        comparison_0.save(save_path)

        save_path = os.path.join(output_dir, f"mask_1_{load_epoch}_epoch_{image_name}")
        comparison_1.save(save_path)

        save_path = os.path.join(output_dir, f"mask_2_{load_epoch}_epoch_{image_name}")
        comparison_2.save(save_path)

        save_path = os.path.join(output_dir, f"final_{load_epoch}_epoch_{image_name}")
        final_output.save(save_path)

        save_path = os.path.join(output_dir, f"no_mask_0_{load_epoch}_epoch_{image_name}")
        comparison_no_mask_0.save(save_path)

        save_path = os.path.join(output_dir, f"no_mask_1_{load_epoch}_epoch_{image_name}")
        comparison_no_mask_1.save(save_path)

        save_path = os.path.join(output_dir, f"no_mask_2_{load_epoch}_epoch_{image_name}")
        comparison_no_mask_2.save(save_path)

    print("Inference completed...")

def plot_losses(history):

    epochs = range(1, len(history['recon']) + 1)

    plt.figure(figsize=(12, 5))
    
    plt.plot(epochs, history['recon'], 'y-', label='Reconstruction Loss')
    plt.title('Reconstruction Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.savefig('training_results/training_losses.png')

if __name__ == '__main__':

    train()