
import torch.nn as nn

class DownConvBlock(nn.Module):
    def __init__(self,in_ch,out_ch,kernel_size,stride,padding):
        super().__init__()
        downconv=nn.Conv2d(in_ch,out_ch,kernel_size=kernel_size,stride=stride,padding=padding)
        downnorm=nn.InstanceNorm2d(out_ch)
        downrelu=nn.ReLU(True)
        self.model=nn.Sequential(
            downconv,
            downnorm,
            downrelu,
        )
    def forward(self,x):
        return self.model(x)

class UpConvBlock(nn.Module):
    def __init__(self,in_ch,out_ch,kernel_size,stride,padding,output_padding):
        super().__init__()
        upconv=nn.ConvTranspose2d(in_ch,out_ch,kernel_size=kernel_size,stride=stride,padding=padding,output_padding=output_padding)
        uprelu=nn.ReLU(True)
        upnorm=nn.InstanceNorm2d(out_ch)
        self.model=nn.Sequential(
            upconv,
            upnorm,
            uprelu,
        )
    def forward(self,x):
        return self.model(x)

class ResBlock(nn.Module):
    def __init__(self,in_ch):
        super().__init__()
        self.model=nn.Sequential(
            nn.Conv2d(in_channels=in_ch,out_channels=in_ch,kernel_size=3,stride=1,padding=1),
            nn.InstanceNorm2d(in_ch),
            nn.ReLU(True),
            nn.Conv2d(in_channels=in_ch,out_channels=in_ch,kernel_size=3,stride=1,padding=1),
            nn.InstanceNorm2d(in_ch)
        )
    def forward(self,x):
        return x+self.model(x)