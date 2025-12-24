import os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_transforms():
    # 针对食物图像优化的数据增强方案
    data_transforms = {
        'train': transforms.Compose([
            # 基础尺寸调整
            transforms.Resize(256),
            # 增加数据多样性的增强变换
            transforms.RandomResizedCrop(224, scale=(0.7, 1.2), ratio=(0.8, 1.2)),  # 扩大裁剪和比例范围
            transforms.RandomHorizontalFlip(p=0.5),  # 水平翻转
            transforms.RandomVerticalFlip(p=0.2),  # 垂直翻转（适合某些食物）
            transforms.RandomRotation(degrees=10),  # 增加旋转角度
            transforms.ColorJitter(brightness=0.3, contrast=0.3,  saturation=0.4,  hue=0.1),
                                     # 增加亮度变化 # 增加对比度变化 # 增加饱和度变化 # 增加色调变化
            transforms.RandomAffine(
                degrees=5,
                translate=(0.1, 0.1),
                scale=(0.9, 1.1)
            ),
            transforms.RandomGrayscale(p=0.1),  # 增加灰度变换
            transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 3.0)),  # 增加高斯模糊
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ]),
        'test': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    }
    return data_transforms


def get_dataloaders(data_dir, batch_size=32, num_workers=4, pin_memory=True):
    """加载食物数据集（含增强）"""
    data_transforms = get_transforms()
    image_datasets = {
        'train': datasets.ImageFolder(
            root=os.path.join(data_dir, 'train'),
            transform=data_transforms['train']
        ),
        'test': datasets.ImageFolder(
            root=os.path.join(data_dir, 'test'),
            transform=data_transforms['test']
        )
    }

    # 验证类别一致性（食物数据集常见问题）
    assert image_datasets['train'].classes == image_datasets['test'].classes, \
        "Train and test class names do not match! (常见于食物数据集划分错误)"

    # 创建DataLoader
    dataloaders = {
        'train': DataLoader(
            image_datasets['train'],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory
        ),
        'test': DataLoader(
            image_datasets['test'],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
    }

    return dataloaders, image_datasets['train'].classes