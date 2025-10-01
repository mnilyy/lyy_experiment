# from models.BCSSunet import UNet
# import torch
#
# model = UNet(num_channels=3,num_classes=1)
#
# x = torch.randn(2,3,512,512)
# logits = model(x)
# print("logits.shape:", logits.shape)   # expect (2,1,512,512)


from models.unet import UNet
import torch

model = UNet(in_channels=3, num_classes=1, base_c=64, bilinear=True, norm='in')
print("Params:", model.num_params())
x = torch.randn(2,3,512,512)
logits = model(x)
print("logits.shape:", logits.shape)   # expect (2,1,512,512)
