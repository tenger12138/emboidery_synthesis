import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset,DataLoader
from pathlib import Path
import torchvision.transforms as transforms
from PIL import Image
import torchvision.models as models
from . import util
from .blocks import DownConvBlock,UpConvBlock,ResBlock


DEVICE="cuda" if torch.cuda.is_available() else "cpu"
# add condition input in the generator (stitch label)
# improve the generation capability by enhancing the high frequency channels


class Generator(nn.Module):
    def __init__(self, in_ch=3,out_ch=3, ngf=64, n_resblocks=9):
        super().__init__()
        self.init_conv=nn.Sequential(
            nn.Conv2d(in_ch,ngf,kernel_size=7,stride=1,padding=3),
            nn.InstanceNorm2d(ngf),
            nn.ReLU(True)
        )

        self.down1=DownConvBlock(ngf,ngf*2,kernel_size=3,stride=2,padding=1) # [128,128]
        self.down2=DownConvBlock(ngf*2,ngf*4,kernel_size=3,stride=2,padding=1) # [64,64]
        self.down3=DownConvBlock(ngf*4,ngf*8,kernel_size=3,stride=2,padding=1) # [32,32]
        self.down4=DownConvBlock(ngf*8,ngf*8,kernel_size=3,stride=2,padding=1) # [16,16]
        self.resblocks=nn.Sequential(*[ResBlock(in_ch=ngf*8) for _ in range(n_resblocks)])
        self.up1=UpConvBlock(ngf*8,ngf*8,kernel_size=3,stride=2,padding=1,output_padding=1) # [32,32]
        self.up2=UpConvBlock(ngf*8*2,ngf*4,kernel_size=3,stride=2,padding=1,output_padding=1) # [64,64]
        self.up3=UpConvBlock(ngf*8,ngf*2,kernel_size=3,stride=2,padding=1,output_padding=1) # [128,128]
        self.up4=UpConvBlock(ngf*4,ngf,kernel_size=3,stride=2,padding=1,output_padding=1) # [256,256]
        self.out_conv=nn.Sequential(
            nn.Conv2d(ngf,out_ch,kernel_size=7,stride=1,padding=3),
            # no batchnorm in the last layer, avoiding distortion in the reference
            # using Tanh to project input to [-1,1] ,consistent with input images
            nn.Tanh()
        )

        self.model=nn.Sequential(
            self.init_conv,
            self.down1,
            self.down2,
            self.down3,
            self.resblocks,
            self.up1,
            self.up2,
            self.up3,
            self.out_conv
        )
    
    def forward(self,x):
        d0=self.init_conv(x)
        d1=self.down1(d0) # [128,128]
        d2=self.down2(d1) # [64,64]
        d3=self.down3(d2) # [32,32]
        d4=self.down4(d3) # [16,16]
        r=self.resblocks(d4)
        u1=self.up1(r) # [32,32]
        u1=torch.cat([u1,d3],dim=1)
        u2=self.up2(u1) # [64,64]
        u2=torch.cat([u2,d2],dim=1)
        u3=self.up3(u2) # [128,128]
        u3=torch.cat([u3,d1],dim=1)
        u4=self.up4(u3) # [256,256]
        out=self.out_conv(u4)
        return out

class Discriminator50(nn.Module):
    # 50*50 receptive field
    def __init__(self, in_ch=3, base=64):
        super().__init__()
        
        # Layer 0: k=4, s=2
        self.l0 = nn.Sequential(
            nn.Conv2d(in_ch, base, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Layer 1: k=4, s=2
        self.l1 = nn.Sequential(
            nn.Conv2d(base, base*2, 4, 2, 1),
            nn.BatchNorm2d(base*2),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Layer 2: k=3, s=1
        self.l2 = nn.Sequential(
            nn.Conv2d(base*2, base*4, 3, 1, 1),
            nn.BatchNorm2d(base*4),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Layer 3: k=3, s=1
        self.l3 = nn.Sequential(
            nn.Conv2d(base*4, base*8, 3, 1, 1),
            nn.BatchNorm2d(base*8),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.l4 = nn.Sequential(
            nn.Conv2d(base*8, base*8, 3, 1, 1),
            nn.BatchNorm2d(base*8),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.l5 = nn.Sequential(
            nn.Conv2d(base*8, base*8, 3, 1, 1),
            nn.BatchNorm2d(base*8),
            nn.LeakyReLU(0.2, inplace=True)
        )
        # Final output layer
        # k=3, s=1
        self.final = nn.Conv2d(base*8, 1, 3, 1, 1)

        self.model = nn.Sequential(self.l0, self.l1, self.l2, self.l3, self.l4, self.l5, self.final)

    def forward(self, x):
        return self.model(x)
     
    
class Discriminator37(nn.Module):
    # 37*37 receptive field
    def __init__(self,in_ch,ngf=64):
        super().__init__()
        self.init_conv=nn.Sequential(
            nn.Conv2d(in_ch,ngf,kernel_size=7,stride=1,padding=3),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True)
        )
        self.conv1=DownConvBlock(ngf,ngf*2,kernel_size=3,stride=2,padding=1)
        self.conv2=DownConvBlock(ngf*2,ngf*4,kernel_size=3,stride=2,padding=1)
        self.conv3=DownConvBlock(ngf*4,ngf*8,kernel_size=3,stride=2,padding=1)
        self.final_conv=nn.Conv2d(ngf*8,1,kernel_size=3,stride=1,padding=1)
        self.model=nn.Sequential(
            self.init_conv,
            self.conv1,
            self.conv2,
            self.conv3,
            self.final_conv
        )
    
    def forward(self,x):
        out_map=self.model(x)
        return out_map


class Discriminator17(nn.Module):
    # 17*17 receptive field
    def __init__(self,in_ch,ngf=64):
        super().__init__()
        self.init_conv=nn.Sequential(
            nn.Conv2d(in_ch,ngf,kernel_size=3,stride=1,padding=1),
            nn.LeakyReLU(True)
        )
        self.conv1=nn.Sequential(
            nn.Conv2d(ngf,ngf*2,kernel_size=3,stride=2,padding=1),
            nn.InstanceNorm2d(ngf*2),
            nn.LeakyReLU(True)
            )
        self.conv2=nn.Sequential(
            nn.Conv2d(ngf*2,ngf*4,kernel_size=3,stride=1,padding=1),
            nn.InstanceNorm2d(ngf*4),
            nn.LeakyReLU(True)
            )
        self.conv3=nn.Sequential(
            nn.Conv2d(ngf*4,ngf*8,kernel_size=3,stride=1,padding=1),
            nn.InstanceNorm2d(ngf*8),
            nn.LeakyReLU(True)
            )
        self.final_conv=nn.Conv2d(ngf*8,1,kernel_size=3,stride=1,padding=1)
        self.model=nn.Sequential(
            self.init_conv,
            self.conv1,
            self.conv2,
            self.conv3,
            self.final_conv
        )
    
    def forward(self,x):
        out_map=self.model(x)
        return out_map



class GANLoss(nn.Module):
    def __init__(self,target_real_label=1.0,target_fake_label=0.0):
        super().__init__()
        self.register_buffer("real_label", torch.tensor(target_real_label))
        self.register_buffer("fake_label", torch.tensor(target_fake_label))
        # self.loss=nn.BCEWithLogitsLoss()
        self.loss=nn.MSELoss() # LSGAN

    def get_target_tensor(self,prediction,target_is_real):
        if target_is_real:
            target_tensor=self.real_label
        else:
            target_tensor=self.fake_label
        return target_tensor.expand_as(prediction)
    
    def __call__(self,prediction,target_is_real):
        target_tensor=self.get_target_tensor(prediction,target_is_real)
        loss=self.loss(prediction,target_tensor)
        return loss


class GANScheduler:
    def __init__(self,patience=3):
        self.patience=patience
        self.D_strong_count=0
        self.G_strong_count=0
        self.update_D=True
        self.update_G=True
        self.D_steps=1
        self.G_steps=1
    
    def step(self,D_real,D_fake):
        if D_real>0.9 and D_fake<0.1:
            self.D_strong_count+=1
            self.G_strong_count=0
        else:
            self.D_strong_count=max(0,self.D_strong_count-1)
        
        if D_fake>0.7:
            self.G_strong_count+=1
            self.D_strong_count=0
        else:
            self.G_strong_count=max(0,self.G_strong_count-1)

        if self.D_strong_count>=self.patience:
            self.update_D=False
            self.D_steps=0
            self.G_steps=3
            self.D_strong_count=0
        elif self.G_strong_count>=self.patience:
            self.update_D=True
            self.D_steps=3
            self.G_steps=1
            self.G_strong_count=0
        else:
            self.update_D=True
            self.update_G=True
            self.D_steps=1
            self.G_steps=1
        
        return self.update_D,self.update_G,self.D_steps,self.G_steps
        

class EmbroideryDataset(Dataset):
    def __init__(self,root_path,image_size=256):
        super().__init__()
        self.root_path=Path(root_path)
        self.image_size=image_size
        self.c_dir=self.root_path / "c"
        self.e_dir=self.root_path / "e"
        self.pair_paths=[]
        for c_path in self.c_dir.glob("*.png"):
            e_path=self.e_dir/c_path.name
            self.pair_paths.append((c_path,e_path))
        self.transform=transforms.Compose([
            transforms.Resize((self.image_size,self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5,0.5,0.5],std=[0.5,0.5,0.5])
        ])
    def __len__(self):
        return len(self.pair_paths)
    
    def __getitem__(self, index):
        c_path,e_path=self.pair_paths[index]
        c_img=Image.open(c_path).convert("RGB")
        e_img=Image.open(e_path).convert("RGB")
        c_img=self.transform(c_img)
        e_img=self.transform(e_img)
        return {"content":c_img, "embroidery":e_img}
    
class TestDataset(Dataset):
    def __init__(self,root_path):
        super().__init__()
        self.root_path=Path(root_path)
        self.image_paths=[]
        for image_path in self.root_path.glob("*.png"):
            self.image_paths.append(image_path)
        self.transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5,0.5,0.5],std=[0.5,0.5,0.5])
    ])
    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        path=self.image_paths[index]
        file_name=Path(path).stem
        test_image=Image.open(path).convert("RGB")
        test_image=self.transform(test_image)
        return {"content":test_image, "image_name":file_name}


class EmbroideryDataloader:
    def __init__(self,dataset_root,batch_size=4,shuffle=True,num_workers=0,pin_memory=True):
        self.dataset=EmbroideryDataset(dataset_root)
        self.batch_size=batch_size
        self.shuffle=shuffle
        self.num_workers=num_workers
        self.pin_memory=pin_memory
        self.dataloader=DataLoader(self.dataset,batch_size=self.batch_size,shuffle=self.shuffle,num_workers=self.num_workers,pin_memory=self.pin_memory)

    def get_dataloader(self):
        return self.dataloader

class TestDataloader:
    def __init__(self,dataset_root,batch_size=1,shuffle=True,num_workers=0,pin_memory=True):
        self.dataset=TestDataset(dataset_root)
        self.batch_size=batch_size
        self.shuffle=shuffle
        self.num_workers=num_workers
        self.pin_memory=pin_memory
        self.dataloader=DataLoader(self.dataset,batch_size=self.batch_size,shuffle=self.shuffle,num_workers=self.num_workers,pin_memory=self.pin_memory)
    
    def get_dataloader(self):
        return self.dataloader


def create_dataloader(dataset_root,batch_size,isTrain=True):
    if isTrain:
        dataset=EmbroideryDataloader(dataset_root=dataset_root,batch_size=batch_size)
    else:
        dataset=TestDataloader(dataset_root=dataset_root,batch_size=batch_size)
    dataloader=dataset.get_dataloader()
    return dataloader

class HyperParameters:
    def __init__(self,start_epoch=1,num_epoch=100,batch_size=2,print_freq=100,save_latest_freq=2000,save_epoch_freq=5,display_freq=2000):
        self.start_apoch=start_epoch
        self.num_epoch=num_epoch
        self.batch_size=batch_size
        self.print_freq=print_freq
        self.save_latest_freq=save_latest_freq
        self.save_epoch_freq=save_epoch_freq
        self.display_freq=display_freq

def print_current_losses(epoch,epoch_iteration,current_losses,D_strong,G_strong):
    message=f"epoch:{epoch}, epoch_interation:{epoch_iteration}"
    for k,v in current_losses.items():
        message+=f", {k}:{v:.3f}"
    if D_strong:
        message+=" *D strong"
    if G_strong:
        message+=" *G strong"
    message+="\n"
    print(message)

def save_current_results(results,epoch):
    checkpoints_dir=Path("checkpoints")
    image_dir=checkpoints_dir/"images"
    os.makedirs(image_dir,exist_ok=True)
    for label,image in results.items():
        image_numpy=util.tensor2img(image)
        img_path=image_dir/f"epoch{epoch:03d}_{label}.png"
        util.save_image(image_numpy,img_path)

def save_test_results(result,epoch):
    results_dir=Path("results")
    current_results_dir=results_dir/"current_results"
    os.makedirs(current_results_dir,exist_ok=True)
    image=result["fake_embroidery"]
    image_name=result["image_name"]
    image_numpy=util.tensor2img(image)
    if isinstance(epoch,int):
        img_path=current_results_dir/f"epoch{epoch:03d}_{image_name}.png"
    else:
        img_path=current_results_dir/f"epoch{epoch}_{image_name}.png"
    util.save_image(image_numpy,img_path)

class VGGFeatures(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.vgg=models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features.eval().to(DEVICE)
        self.vgg.requires_grad_(False)
        self.selected_layers=layers
        self.model=self.vgg[:max(layers)+1]
        for param in self.model.parameters():
            param.requires_grad=False
        
    def forward(self,x):
        feats=[]
        for i,layer in enumerate(self.model):
            x=layer(x)
            if i in self.selected_layers:
                feats.append(x)
        
        return feats

def get_gram_matrix(feature_map):
    B,C,H,W=feature_map.size()
    feature=feature_map.view(B,C,H*W)
    gram=torch.bmm(feature,feature.transpose(1,2))
    
    return gram/(H*W)

def tensor2vgg_input(x):
    device=x.device
    x=(x+1.0)/2.0
    x=x.clamp(0,1)
    mean=torch.tensor([0.485,0.456,0.406],device=device).view(1,3,1,1)
    std=torch.tensor([0.229,0.224,0.225],device=device).view(1,3,1,1)
    x=(x-mean)/std

    return x

class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # selected vgg layers
        self.layers=[0,5,10,19,28]
        self.vgg=VGGFeatures(layers=self.layers)
        self.loss=nn.MSELoss()

    def forward(self,prediction,target):
        prediction=tensor2vgg_input(prediction)
        target=tensor2vgg_input(target)
        pred_feats=self.vgg(prediction)
        target_feats=self.vgg(target)
        style_loss=0
        for pred_feat,target_feat in zip(pred_feats,target_feats):
            style_loss+=self.loss(pred_feat,target_feat)
        
        return style_loss
