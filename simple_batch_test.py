import torch

# 模拟CPS训练中的batch数据
batch_size = 4

# 模拟labeled batch
labeled_imgs = torch.randn(batch_size, 3, 512, 512)  # 4张带标签图片
labeled_masks = torch.randn(batch_size, 1, 512, 512)  # 4张对应的标签

# 模拟unlabeled batch  
unlabeled_imgs = torch.randn(batch_size, 3, 512, 512)  # 4张无标签图片

print("CPS训练中每个iteration的数据处理:")
print(f"labeled_imgs形状: {labeled_imgs.shape}")
print(f"labeled_masks形状: {labeled_masks.shape}")
print(f"unlabeled_imgs形状: {unlabeled_imgs.shape}")

print(f"\n每个iteration处理的图片数量:")
print(f"- 带标签图片: {labeled_imgs.shape[0]}张")
print(f"- 无标签图片: {unlabeled_imgs.shape[0]}张")
print(f"- 总计每个iteration处理: {labeled_imgs.shape[0] + unlabeled_imgs.shape[0]}张图片")

print(f"\n数据使用说明:")
print(f"- labeled_imgs用于监督学习(有真实标签)")
print(f"- unlabeled_imgs用于生成伪标签进行半监督学习")
print(f"- 两个模型互相为对方生成伪标签")

# 计算总的训练数据量
total_labeled = 303
total_unlabeled = 1215
batches_per_epoch = total_labeled // batch_size

print(f"\n实际训练数据统计:")
print(f"- 总labeled数据: {total_labeled}张")
print(f"- 总unlabeled数据: {total_unlabeled}张")
print(f"- 每个epoch的batch数: {batches_per_epoch}")
print(f"- 每个epoch使用labeled数据: {batches_per_epoch * batch_size}张")
print(f"- 每个epoch使用unlabeled数据: {batches_per_epoch * batch_size}张")
print(f"- 每个epoch总处理图片: {batches_per_epoch * batch_size * 2}张")
