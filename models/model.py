import torch
import torch.nn as nn
from  torch.optim import lr_scheduler
from pathlib import Path
from collections import OrderedDict
import torch.distributed as dist
from .networks import Generator,Discriminator37,GANLoss,GANScheduler,PerceptualLoss

DEVICE="cuda" if torch.cuda.is_available() else "cpu"
class EmbroiderySysthesisModel(nn.Module):
    def __init__(self,in_ch=3,out_ch=3,ngf=64,lr=0.0002,beta1=0.9,lambda_l1=20,lambda_perceptual=60,isTrain=True):
        super().__init__()
        self.device=DEVICE
        self.lr=lr
        self.beta1=beta1
        self.lambda_l1=lambda_l1
        self.lambda_perceptual=lambda_perceptual
        self.isTrain=isTrain
        self.G=Generator(in_ch=in_ch,out_ch=out_ch,ngf=ngf)
        self.D=Discriminator37(in_ch+out_ch,ngf)
        self.optimizers=[]
        self.optimizerG=torch.optim.Adam(self.G.parameters(),lr=self.lr,betas=(self.beta1,0.999))
        self.optimizerD=torch.optim.Adam(self.D.parameters(),lr=self.lr,betas=(self.beta1,0.999))
        self.optimizers.append(self.optimizerG);self.optimizers.append(self.optimizerD)
        self.GANLoss=GANLoss().to(self.device)
        self.L1Loss=torch.nn.L1Loss()
        self.PerceptualLoss=PerceptualLoss()
        self.loss_names=["G_GAN","G_L1","D_real","D_fake"]
        if self.isTrain:
            self.model_names=["G","D"]
        else:
            self.model_names=["G"]
        if self.isTrain:
            self.visual_names=["real_content","real_embroidery","fake_embroidery"]
        else:
            self.visual_names=["fake_embroidery","image_name"]
        self.save_dir=Path("checkpoints")
        self.scheduler=GANScheduler(patience=3)
        self.D_strong=False
        self.G_strong=False

    def set_requires_grad(self,net,requires_grad=False):
        for param in net.parameters():
            param.requires_grad=requires_grad

    def set_input(self,input):
        self.real_content=input["content"].to(self.device)
        self.real_embroidery=input["embroidery"].to(self.device)
    
    def set_test_input(self,input):
        self.real_content=input["content"].to(self.device)
        self.image_name=input["image_name"]

    def forward(self):
        self.fake_embroidery=self.G(self.real_content)
        
    def backward_D(self,update=True):
        # Fake
        fake_CE=torch.cat((self.real_content,self.fake_embroidery),dim=1)
        pred_fake=self.D(fake_CE.detach())
        self.loss_D_fake=self.GANLoss(pred_fake,False)
        # Real
        real_CE=torch.cat([self.real_content,self.real_embroidery],dim=1)
        pred_real=self.D(real_CE.detach())
        self.loss_D_real=self.GANLoss(pred_real,True)
        self.loss_D=(self.loss_D_fake+self.loss_D_real)*0.5
        if update:
            self.loss_D.backward()
    
    def backward_G(self):
        # Fake
        fake_CE=torch.cat([self.real_content,self.fake_embroidery],dim=1)
        pred_fake=self.D(fake_CE)
        self.loss_G_GAN=self.GANLoss(pred_fake,True)
        self.loss_G_L1=self.L1Loss(self.fake_embroidery,self.real_embroidery)*self.lambda_l1
        self.loss_G_Style=self.PerceptualLoss(self.fake_embroidery,self.real_embroidery)*self.lambda_perceptual
        self.loss_G=self.loss_G_GAN+self.loss_G_L1
        self.loss_G.backward()

    def optimize_parameters(self):
        self.forward()
        # get strength of D and G
        self.backward_D(update=False)
        update_D,update_G,D_steps,G_steps=self.scheduler.step(self.loss_D_real,self.loss_D_fake)
        if D_steps>1:
            self.G_strong=True
            self.D_strong=False
        elif  G_steps>1:
            self.G_strong=False
            self.D_strong=True
        else:
            self.G_strong=False
            self.D_strong=False
        # update D
        if update_D:
            for _ in range(D_steps):
                self.set_requires_grad(self.D,True)
                self.optimizerD.zero_grad()
                self.backward_D()
                self.optimizerD.step()
        # update G
        if update_G:
            for _ in range(G_steps):
                self.forward()
                self.set_requires_grad(self.D,False)
                self.optimizerG.zero_grad()
                self.backward_G()
                self.optimizerG.step()

    def get_current_losses(self):
        losses=OrderedDict()
        for name in self.loss_names:
            losses[name]=float(getattr(self,"loss_"+name))
        return losses,self.D_strong,self.G_strong
    
    def get_current_results(self):
        visuals=OrderedDict()
        for name in self.visual_names:
            visuals[name]=getattr(self,name)
        return visuals
    
    def save_networks(self,epoch):
        # save in the main process
        if not dist.is_initialized() or dist.get_rank()==0:
            for name in self.model_names:
                save_filename=f"{epoch}_net_{name}.pth"
                save_path=self.save_dir/save_filename
                model_to_save=getattr(self,name)
                torch.save(model_to_save.state_dict(),save_path)
    
    def set_up(self,load_epoch=None,total_epoch=400):
        for name in self.model_names:
            net=getattr(self,name)
            if load_epoch!=None:
                file_name=f"{load_epoch}_net_{name}.pth"
                load_path=self.save_dir/file_name
                state_dict=torch.load(load_path,map_location=str(self.device),weights_only=True)
                net.load_state_dict(state_dict)

            net.to(self.device)
            if self.isTrain:
                self.schedulers=[self.get_scheduler(optimizer,total_epoch) for optimizer in self.optimizers]

    def update_learning_rate(self):
        for scheduler in self.schedulers:
            scheduler.step()
    
    def get_scheduler(self,optimizer,total_epoch):
        def get_lr_lambda(epoch):
            if epoch<=total_epoch//2:
                return 1.0
            else:
                return 1.0-max(0,epoch-total_epoch//2)/total_epoch//2
        scheduler=lr_scheduler.LambdaLR(optimizer,lr_lambda=get_lr_lambda)

        return scheduler
    
    def test(self):
        with torch.no_grad():
            self.forward()