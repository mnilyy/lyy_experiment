import torch
from torch.utils.data import DataLoader, Subset
import os
import yaml
from datasets.dataset import BasenameSegDataset
from datasets.transforms import build_pipeline_from_list, A_Resize, A_HFlip, A_Normalize, A_ToTensorV2, A_VFlip

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def build_dataloader_for_dataset(ds_dir, split, img_size, batch_size, num_workers, max_samples=None, shuffle=False, pipeline=None):
    split_file = os.path.join(ds_dir, f"{split}.txt")
    dataset = BasenameSegDataset(ds_dir, split_file, img_size=img_size, pipeline=pipeline)
    
    if max_samples and len(dataset) > max_samples:
        indices = torch.randperm(len(dataset))[:max_samples]
        dataset = Subset(dataset, indices)
    
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, 
                       num_workers=num_workers, pin_memory=True, drop_last=True)
    return dataset, loader

def split_labeled_unlabeled(dataset, labeled_ratio, seed=42):
    torch.manual_seed(seed)
    n_total = len(dataset)
    n_labeled = int(n_total * labeled_ratio)
    
    indices = torch.randperm(n_total)
    labeled_indices = indices[:n_labeled]
    unlabeled_indices = indices[n_labeled:]
    
    labeled_subset = Subset(dataset, labeled_indices)
    unlabeled_subset = Subset(dataset, unlabeled_indices)
    
    return labeled_subset, unlabeled_subset

# 测试配置
cfg = load_config('config/default.yaml')
data_root = cfg['data']['root']
ds_name = 'bladder'
ds_dir = os.path.join(data_root, ds_name)
batch_size = 4

my_custom_train_transforms = [
    A_HFlip(p=0.5),
    A_VFlip(p=0.5),
    A_Resize(512, 512),
    A_Normalize(mean=(0.0,0.0,0.0), std=(1.0,1.0,1.0)),
    A_ToTensorV2()
]
my_custom_pipeline = build_pipeline_from_list(my_custom_train_transforms)

# 构建数据集
full_train_ds, _ = build_dataloader_for_dataset(
    ds_dir, 'train', None, batch_size, 0, 
    max_samples=None, shuffle=False, pipeline=my_custom_pipeline
)

# 分割数据
labeled_subset, unlabeled_subset = split_labeled_unlabeled(full_train_ds, 0.2)

labeled_loader = DataLoader(labeled_subset, batch_size=batch_size, shuffle=True,
                           num_workers=0, pin_memory=True, drop_last=True)
unlabeled_loader = DataLoader(unlabeled_subset, batch_size=batch_size, shuffle=True,
                             num_workers=0, pin_memory=True, drop_last=True)

print(f"数据集信息:")
print(f"- 总数据: {len(full_train_ds)}")
print(f"- labeled数据: {len(labeled_subset)}")
print(f"- unlabeled数据: {len(unlabeled_subset)}")
print(f"- labeled_loader批次数: {len(labeled_loader)}")
print(f"- unlabeled_loader批次数: {len(unlabeled_loader)}")

# 测试一个batch
labeled_iter = iter(labeled_loader)
unlabeled_iter = iter(unlabeled_loader)

labeled_batch = next(labeled_iter)
unlabeled_batch = next(unlabeled_iter)

labeled_imgs, labeled_masks, _ = labeled_batch
unlabeled_imgs, _, _ = unlabeled_batch

print(f"\n每个batch的数据形状:")
print(f"- labeled_imgs: {labeled_imgs.shape}")
print(f"- labeled_masks: {labeled_masks.shape}")
print(f"- unlabeled_imgs: {unlabeled_imgs.shape}")

print(f"\n每个iteration处理的图片数量:")
print(f"- 带标签图片: {labeled_imgs.shape[0]}张")
print(f"- 无标签图片: {unlabeled_imgs.shape[0]}张")
print(f"- 总计: {labeled_imgs.shape[0] + unlabeled_imgs.shape[0]}张")
