import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import os
from PIL import Image
import cv2
import torch.nn.functional as F
# 自定义数据集类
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
        content_bgr = cv2.imread(content_path)
        embroidery_bgr = cv2.imread(embroidery_path)
        content_l = cv2.cvtColor(content_bgr, cv2.COLOR_BGR2Lab)[:, :, 0][:, :, None]
        embroidery_l = cv2.cvtColor(embroidery_bgr, cv2.COLOR_BGR2Lab)[:, :, 0][:, :, None]
        if self.transform:
            content_img = self.transform(content_l)
            embroidery_img = self.transform(embroidery_l)
        return content_img, embroidery_img, torch.tensor(label, dtype=torch.long)

class VAE(nn.Module):
    def __init__(self, latent_dim = 256):
        super().__init__()
        def downblock(in_ch, out_ch):
            layers = [nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)]
            layers.append(nn.ReLU())
            return nn.Sequential(*layers)
        self.downblock1 = downblock(3, 64) # 128
        self.downblock2 = downblock(64, 128) # 64
        self.downblock3 = downblock(128, 256) # 32
        self.downblock4 = downblock(256, 256) # 16
        self.downblock5 = downblock(256, 256) # 8
        self.flat = nn.Flatten(start_dim=1)
        self.encoder = nn.Sequential(
            self.downblock1,
            self.downblock2,
            self.downblock3,
            self.downblock4,
            self.downblock5,
            self.flat,
        )
        self.fc_mu = nn.Linear(8 * 8 * 256, latent_dim)
        self.fc_logvar = nn.Linear(8 * 8 * 256, latent_dim)

        self.decoder_input = nn.Linear(latent_dim, 8 * 8 * 256)
        def upblock(in_ch, out_ch):
            layers = [nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)]
            layers.append(nn.ReLU())
            return nn.Sequential(*layers)
        self.upblock5 = upblock(256, 256) # 16
        self.upblock4 = upblock(256, 256) # 32
        self.upblock3 = upblock(256, 128) # 64
        self.upblock2 = upblock(128, 64) # 128
        self.upblock1 = upblock(64, 3) # 256
        self.tanh = nn.Tanh()
        self.decoder = nn.Sequential(
            self.upblock1,
            self.upblock2,
            self.upblock3,
            self.upblock4,
            self.upblock5,
            self.tanh,
        )
    
    def encode(self, x):
        down_x = self.encoder(x)
        mu = self.fc_mu(down_x)
        logvar = self.fc_logvar(down_x)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(logvar * 0.5)
        noise = torch.randn_like(mu)
        return mu + noise * std
    
    def decode(self, z):
        reshaped_z = self.decoder_input(z).view(-1, 256, 8, 8)
        return self.decoder(reshaped_z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z)
    
    def loss_function(self, x):
        pass


# Label Encoder
class LabelEncoder(nn.Module):
    def __init__(self, num_classes=3, z_dim=512):
        super(LabelEncoder, self).__init__()
        self.embedding = nn.Embedding(num_classes, z_dim)
        self.noise_scaler = nn.Embedding(num_classes, 1)
    def forward(self, label):
        z = self.embedding(label)
        noise_factor = self.noise_scaler(label)
        z = z + torch.randn_like(z) * 0.1
        return z

class AdaIN(nn.Module):
    def __init__(self, channels, z_dim):
        super().__init__()
        # InstanceNorm 不带可学习参数 (affine=False)
        self.norm = nn.InstanceNorm2d(channels, affine=False)
        # 从 z 映射到缩放(gamma)和偏移(beta)
        self.fc = nn.Linear(z_dim, channels * 2)

    def forward(self, x, z):
        # 预测参数
        style = self.fc(z).view(z.size(0), -1, 1, 1)
        gamma, beta = torch.chunk(style, 2, dim=1)
        
        # 应用归一化和变换
        out = self.norm(x)
        return out * gamma + beta
    
class SPADE(nn.Module):
    def __init__(self, channels, z_dim):
        super().__init__()
        self.norm = nn.InstanceNorm2d(channels, affine=False)

        self.fused_conv = nn.Sequential(
            nn.Conv2d(channels + z_dim, channels, kernel_size=1, stride=1, padding=0),
            nn.InstanceNorm2d(channels),
        )
    def forward(self, x, z):
        z_map = z.view(z.size(0), -1, 1, 1).expand(-1, -1, x.size(2), x.size(3))
        fused_x = self.fused_conv(torch.cat([x, z_map], dim=1))
        return fused_x

class CrossAttention(nn.Module):
    def __init__(self, channels, z_dim):
        super().__init__()
        self.Q = nn.Linear(channels, channels)
        self.K = nn.Linear(z_dim, channels)
        self.V = nn.Linear(z_dim, channels)
        self.channels = channels
        self.z_dim = z_dim
        self.norm = nn.InstanceNorm2d(channels, affine=False)
    def forward(self, x, z):
        B, C, H, W = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(B, H*W, C)
        z_flat = z.reshape(B, -1, self.z_dim)
        # B, 1, C = z.shape
        q = self.Q(x_flat)
        k = self.K(z_flat)
        v = self.V(z_flat)
        attn = F.sigmoid((q @ k.permute(0, 2, 1)) / (self.channels ** 0.5))
        # attn.shape = B, H*W, 1
        attn = attn @ v
        # attn.shape = B, H*W, C
        attn = attn.permute(0, 2, 1).reshape(B, C, H, W)
        return self.norm(x + attn)


class ResBlock(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=1, padding=1, padding_mode="zeros"),
            nn.InstanceNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, 3, stride=1, padding=1, padding_mode="zeros"),
            nn.InstanceNorm2d(in_ch)
        )
    def forward(self, x):
        return x + self.block(x)
# 生成器 (U-Net with condition, now using z instead of label)
class Generator(nn.Module):
    def __init__(self, z_dim=512):
        super(Generator, self).__init__()
        self.z_dim = z_dim

        # --- 编码器 (Downsampling) ---
        # 编码器通常保持 InstanceNorm，用于提取图像内容特征
        def down_block(in_c, out_c, norm=True):
            layers = [nn.Conv2d(in_c, out_c, 4, stride=2, padding=1, padding_mode="zeros")]
            if norm:
                layers.append(nn.InstanceNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.down1 = down_block(1, 64, norm=False)
        self.down2 = down_block(64, 128)
        self.down3 = down_block(128, 256)
        self.down4 = down_block(256, 512)
        self.down5 = down_block(512, 512, norm=False)
        self.resblocks = nn.Sequential(*[ResBlock(512) for _ in range(6)])
        
        # self.down6 = down_block(512, 512, norm=False)
        # self.down7 = down_block(512, 512)
        # self.down8 = down_block(512, 512, norm=False)
        
        # --- 解码器 (Upsampling with AdaIN) ---
        # 在解码器每层注入 z 样式
        def up_conv(in_c, out_c):
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(in_c, out_c, 3, stride=1, padding=1, padding_mode="zeros"),
            )

        self.up1 = up_conv(512, 512)
        # self.adain1 = AdaIN(256, z_dim)
        self.spade1 = SPADE(512, z_dim)
        self.attn1 = CrossAttention(512, z_dim)
        
        # self.up2 = up_conv(1024, 512) # concat: 512+512
        # self.adain2 = AdaIN(512, z_dim)
        
        # self.up3 = up_conv(1024, 512)
        # self.adain3 = AdaIN(512, z_dim)
        
        # self.up4 = up_conv(1024, 512)
        # self.adain4 = AdaIN(512, z_dim)
        
        self.up5 = up_conv(512, 256)
        self.spade5 = SPADE(256, z_dim)
        self.attn5 = CrossAttention(256, z_dim)
        # self.adain5 = AdaIN(256, z_dim)
        
        self.up6 = up_conv(256, 128)
        # self.adain6 = AdaIN(128, z_dim)
        self.spade6 = SPADE(128, z_dim)
        self.attn6 = CrossAttention(128, z_dim)
        
        self.up7 = up_conv(128, 64)
        # self.adain7 = AdaIN(64, z_dim)
        self.spade7 = SPADE(64, z_dim)
        self.attn7 = CrossAttention(64, z_dim)

        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(64, 1, 3, stride=1, padding=1, padding_mode="zeros"),
            nn.Tanh()
        )
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x, z):
        # 1. 编码阶段 (Downsampling)
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        # d6 = self.down6(d5)
        # d7 = self.down7(d6)
        # d8 = self.down8(d7)
        
        r1 = self.resblocks(d5)
        # 2. 解码阶段 (Upsampling) + 注入 z
        # 第一层上采样
        u1 = self.relu(self.attn1(self.up1(r1), z))
        
        # 逐层上采样并使用 Skip Connection 拼接
        # u2 = self.relu(self.adain2(self.up2(torch.cat([u1, d7], 1)), z))
        # u3 = self.relu(self.adain3(self.up3(torch.cat([u2, d6], 1)), z))
        # u4 = self.relu(self.adain4(self.up4(torch.cat([u1, d5], 1)), z))
        u5 = self.relu(self.attn5(self.up5(u1), z))
        u6 = self.relu(self.attn6(self.up6(u5), z))
        u7 = self.relu(self.attn7(self.up7(u6), z))
        
        out = self.final(u7)
        return out
    
    
# 判别器 (PatchGAN with condition)
class Discriminator(nn.Module):
    def __init__(self, num_classes=3, embed_dim=3):
        super(Discriminator, self).__init__()
        def block(in_c, out_c, norm=True):
            layers = [nn.utils.spectral_norm(nn.Conv2d(in_c, out_c, 4, stride=2, padding=1))]
            if norm:
                layers.append(nn.InstanceNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.label_embedding = nn.Embedding(num_classes, embed_dim)
        self.model = nn.Sequential(
            block(1 + 1, 64, norm=False), # 输入: content + embroidery + embed_label
            block(64, 128),
            block(128, 256),
            block(256, 512),
            nn.Conv2d(512, 1, 4, stride=1, padding=1) # 15x15x1 patch
        )
    
    def forward(self, content, embroidery, label):
        # 广播label到图像大小
        z = self.label_embedding(label)
        z = z.view(z.size(0), -1, 1, 1).expand(-1, -1, content.size(2), content.size(3))  
        x = torch.cat([content, embroidery], 1)
        return self.model(x)
    
# 初始化权重
def weights_init(m):
    if hasattr(m, 'skip_init') and m.skip_init == True:
        return

    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
    elif classname.find('Linear') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)

import torchvision.models as models

class VGG19_PerceptualLoss(nn.Module):
    def __init__(self):
        super(VGG19_PerceptualLoss, self).__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        # 截取 VGG 的前 35 层（包含 relu1_2, relu2_2, relu3_4, relu4_4, relu5_4）
        self.features = nn.Sequential(*list(vgg.children())[:35]).eval()
        self.weights = [4.0, 4.0, 1.0, 1.0, 1.0]
        # 冻结参数
        for param in self.features.parameters():
            param.requires_grad = False
        
        # 归一化参数 (ImageNet 标准)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, input_img, target_img):
        # 假设输入是 [-1, 1]，先转换到 [0, 1] 再归一化
        input_img = (input_img + 1) / 2
        target_img = (target_img + 1) / 2
        
        input_norm = (input_img - self.mean) / self.std
        target_norm = (target_img - self.mean) / self.std
        
        loss = 0
        x = input_norm
        y = target_norm
        
        # 计算不同层的 L1 损失（浅层关注几何轮廓，深层关注纹理语义）
        for i, layer in enumerate(self.features):
            x = layer(x)
            y = layer(y)
            # 选择特定的 ReLU 层进行比较 (根据经验选择)
            if i in [2, 7, 12, 21, 30]:
                # idx = [2, 7, 12, 21, 30].index(i)
                loss += torch.nn.functional.l1_loss(x, y)
        return loss

def get_grad_norm(model):
    total_norm = []
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2) # 计算 L2 范数
            total_norm.append(param_norm.item())
    return total_norm

# 训练函数
import time
from tqdm import tqdm  # 新增：进度条
import torchvision.utils as vutils

def train(resume_epoch=None): # 新增参数：指定从哪个 epoch 恢复，None 表示从头开始
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. 基础配置
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256,256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    dataset = EmbroideryDataset('dataset', transform=transform)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=4, pin_memory=True)
    
    # 2. 初始化模型
    netE = LabelEncoder().to(device)
    netG = Generator().to(device)
    netD = Discriminator().to(device)
    
    # 3. 权重初始化（先初始化，如果后续加载了模型，会覆盖这些值）
    netE.apply(weights_init)
    netG.apply(weights_init)
    netD.apply(weights_init)
    
    # 4. 加载指定模型 (恢复训练逻辑)
    start_epoch = 0
    save_dir = 'checkpoints'
    model_dir = os.path.join(save_dir, 'models')
    
    if resume_epoch is not None:
        print(f"--- 正在加载 Epoch {resume_epoch} 的模型权重 ---")
        try:
            netG.load_state_dict(torch.load(os.path.join(model_dir, f'generator_epoch_{resume_epoch}.pth')))
            netD.load_state_dict(torch.load(os.path.join(model_dir, f'discriminator_epoch_{resume_epoch}.pth')))
            netE.load_state_dict(torch.load(os.path.join(model_dir, f'encoder_epoch_{resume_epoch}.pth')))
            start_epoch = resume_epoch
            print(f"成功加载！将从第 {start_epoch + 1} 个 Epoch 开始训练。")
        except FileNotFoundError:
            print(f"错误：未找到 Epoch {resume_epoch} 的模型文件，将从头开始训练。")

    # 5. 定义优化器 (必须在模型加载后定义，或者确保状态也恢复)
    lr_G = 0.0004
    lr_D = 0.0001
    optimizerG_E = optim.Adam(list(netE.parameters()) + list(netG.parameters()), lr=lr_G, betas=(0.5, 0.999))
    scheduler_G_E = optim.lr_scheduler.StepLR(optimizerG_E, step_size=50, gamma=0.5)
    optimizerD = optim.Adam(netD.parameters(), lr=lr_D, betas=(0.5, 0.999))
    
    # 6. 损失函数
    criterionGAN = nn.MSELoss()
    criterionL1 = nn.L1Loss()
    criterionVGG = VGG19_PerceptualLoss().to(device)
    
    # 7. 训练超参数
    num_epochs = 100 # 总训练周期
    lambda_L1 = 10
    lambda_VGG = 1
    sample_dir = os.path.join(save_dir, 'samples')
    os.makedirs(sample_dir, exist_ok=True)

    print("开始训练...\n")
    
    update_D = False
    # 修改：range 从 start_epoch 开始
    for epoch in range(start_epoch, num_epochs):
        progress_bar = tqdm(enumerate(dataloader), total=len(dataloader), 
                            desc=f"Epoch {epoch+1:3d}/{num_epochs}", 
                            ncols=120)
        
        epoch_loss_D = 0.0
        epoch_loss_G = 0.0
        epoch_loss_G_GAN = 0.0
        epoch_loss_G_L1 = 0.0
        epoch_loss_G_VGG = 0.0
        epoch_grad_norm_D = []
        epoch_grad_norm_G = []
        
        # if epoch >= 5:
        #     update_D = True
        for i, (content, real_emboi, label) in progress_bar:
            content, real_emboi, label = content.to(device), real_emboi.to(device), label.to(device)
            
            z = netE(label)
            fake_emboi = netG(content, z)
            loss_D = torch.tensor(0)
            # --- 更新 D ---
            if update_D:
                optimizerD.zero_grad()
                
                pred_real = netD(content, real_emboi, label)
                pred_fake = netD(content, fake_emboi.detach(), label)
                loss_D = (criterionGAN(pred_real, torch.ones_like(pred_real)) + 
                        criterionGAN(pred_fake, torch.zeros_like(pred_fake))) / 2
                loss_D.backward()
                # grad_norm_D = get_grad_norm(netD)
                optimizerD.step()
            
            # --- 更新 G & E ---
            optimizerG_E.zero_grad()
            
            loss_G_GAN = torch.tensor(0)
            if update_D:
                pred_fake = netD(content, fake_emboi, label)
                loss_G_GAN = criterionGAN(pred_fake, torch.ones_like(pred_fake))
            loss_G_L1 = criterionL1(fake_emboi, real_emboi) * lambda_L1
            # loss_G_VGG = criterionVGG(fake_emboi, real_emboi) * lambda_VGG
            loss_G = loss_G_GAN + loss_G_L1 
            loss_G.backward()
            # grad_norm_G = get_grad_norm(netG)
            optimizerG_E.step()
            epoch_loss_D += loss_D.item()
            epoch_loss_G += loss_G.item()
            epoch_loss_G_GAN += loss_G_GAN.item()
            epoch_loss_G_L1 += loss_G_L1.item()
            # epoch_loss_G_VGG += loss_G_VGG.item()
            progress_bar.set_postfix({'D': f'{loss_D.item():.4f}', 'G': f'{loss_G.item():.4f}'})
        scheduler_G_E.step()
        # 计算平均损失
        avg_D = epoch_loss_D / len(dataloader)
        avg_G = epoch_loss_G / len(dataloader)
        avg_G_GAN = epoch_loss_G_GAN / len(dataloader)
        avg_G_L1 = epoch_loss_G_L1 / len(dataloader)
        avg_G_VGG = epoch_loss_G_VGG / len(dataloader)
        
        # 清晰打印 epoch 总结
        current_time = time.strftime("%H:%M:%S")
        print(f"[{current_time}] "
              f"Epoch {epoch+1:3d} | "
              f"Loss_D: {avg_D:.4f} | "
              f"Loss_G: {avg_G:.4f} (GAN: {avg_G_GAN:.4f}, L1: {avg_G_L1/lambda_L1:.4f}, VGG: {avg_G_VGG/lambda_VGG}) | "
              f"LR_G: {optimizerG_E.param_groups[0]['lr']:.6f} LR_D: {optimizerD.param_groups[0]['lr']:.6f}")
        
        # 每 10 epoch 保存模型 + 生成样本图像
        if (epoch + 1) % 10 == 0:
            # 保存模型
            torch.save(netG.state_dict(), os.path.join(model_dir, f'generator_epoch_{epoch+1}.pth'))
            torch.save(netD.state_dict(), os.path.join(model_dir, f'discriminator_epoch_{epoch+1}.pth'))
            torch.save(netE.state_dict(), os.path.join(model_dir, f'encoder_epoch_{epoch+1}.pth'))
            
            print(f"   → Models saved to '{model_dir}' at epoch {epoch+1}")
            
            # 生成并保存样本图像（可选，强烈推荐）
            with torch.no_grad():
                fixed_content, fixed_emboi, fixed_label = next(iter(dataloader))
                fixed_content = fixed_content.to(device)
                fixed_emboi = fixed_emboi.to(device)
                fixed_label = fixed_label.to(device)
                
                z = netE(fixed_label)  
                
                # 生成器输入的是 3 通道数据
                fake_fixed = netG(fixed_content, z)

                # 3. 水平拼接：原图 + 生成图 + 真实图
                vis_img = torch.cat([
                    fixed_content.cpu(),      # 仅包含 RGB 的内容图
                    fake_fixed.cpu(), # 生成的 3 通道刺绣图
                    fixed_emboi.cpu() # 真实的 3 通道刺绣图
                ], dim=3) 

                # 反归一化到 [0,1]
                vis_img = (vis_img + 1) / 2 
                vis_img = torch.clamp(vis_img, 0, 1)
                
                save_path = os.path.join(sample_dir, f'sample_epoch_{epoch+1}.png')
                vutils.save_image(vis_img, save_path, nrow=1, padding=10, pad_value=1)
                print(f"   → Sample image saved: {save_path}")

def test(model_epoch, test_input_dir, test_output_dir, stitch_type='s'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. 加载模型
    netE = LabelEncoder().to(device)
    netG = Generator().to(device)
    # 注意：确保路径与训练保存路径一致
    netE.load_state_dict(torch.load(f'checkpoints/models/encoder_epoch_{model_epoch}.pth'))
    netG.load_state_dict(torch.load(f'checkpoints/models/generator_epoch_{model_epoch}.pth'))
    netE.eval()
    netG.eval()

    # 2. 准备针法 Z 向量
    stitch_dict = {'f': 0, 's': 1, 't': 2}
    label = stitch_dict[stitch_type]
    label = torch.tensor(label, dtype=torch.long).unsqueeze(0).to(device)
    with torch.no_grad():
        z = netE(label)

    # 3. 预处理变换 (仅 Normalize，不 Resize)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    if not os.path.exists(test_output_dir):
        os.makedirs(test_output_dir)

    image_files = [f for f in os.listdir(test_input_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]

    for file_name in image_files:
        img_path = os.path.join(test_input_dir, file_name)
        full_img = Image.open(img_path).convert('RGB')
        input_rgb = transform(full_img)
        
        
        # 4. 直接转换整张图片
        input_tensor = input_rgb.unsqueeze(0).to(device)
        
        print(f"正在处理图像: {file_name} [尺寸: {full_img.size[0]}x{full_img.size[1]}]...")

        with torch.no_grad():
            # 由于使用了 AdaIN，Generator 可以直接接受 256/512/1024 的输入
            fake_img = netG(input_tensor, z)
        
        # 5. 后处理与保存
        # 反归一化
        fake_img = (fake_img.squeeze(0).cpu() + 1) / 2
        fake_img = torch.clamp(fake_img, 0, 1)
        fake_output_pil = transforms.ToPILImage()(fake_img)
        
        # 横向拼接原图对比
        width, height = full_img.size
        comparison = Image.new('RGB', (width * 2, height))
        comparison.paste(full_img, (0, 0))
        comparison.paste(fake_output_pil, (width, 0))
        
        save_path = os.path.join(test_output_dir, f"epoch_{model_epoch}_stitch_{stitch_type}_{file_name}")
        comparison.save(save_path)
        print(f"成功保存至: {save_path}")


if __name__ == '__main__':
    train()
    # test(model_epoch=100, 
    #      test_input_dir='test_dataset', 
    #      test_output_dir='test_results_2', 
    #      stitch_type='s')