import os
import torch
import numpy as np
from torchvision import models
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from data import get_dataloaders
from torchvision.models import ResNet50_Weights
import argparse


class Train:
    def __init__(self, root_path="./food-10_split/", model_name="resnet50",
                 number_classes=10, path="model/params.pkl", loadPretrain=True, batch_size=64):
        self.save_path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

        dataloaders, class_names = get_dataloaders(data_dir=root_path, batch_size=batch_size)
        self.train_loader = dataloaders['train']
        self.test_loader = dataloaders['test']

        if model_name == "resnet50":
            weights = ResNet50_Weights.IMAGENET1K_V1 if loadPretrain else None
            self.model = models.resnet50(weights=weights)
            num_ftrs = self.model.fc.in_features
            # 添加Dropout层增强正则化
            self.model.fc = nn.Sequential(
                nn.Dropout(p=0.5),
                nn.Linear(num_ftrs, number_classes)
            )
        else:
            raise ValueError("Only resnet50 is supported currently.")

        # GPU
        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs!")
            self.model = nn.DataParallel(self.model)
        elif torch.cuda.device_count() == 1:
            print("Using single GPU")
        else:
            print("Using CPU")

        if torch.cuda.is_available():
            self.model = self.model.cuda()

        # 初始化记录指标
        self.train_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.val_losses = []

        # 最佳模型指标
        self.best_val_acc = 0.0
        self.best_val_loss = float('inf')

    def start_train(self, epoch=100, learning_rate=0.001,
                    batch_display=10, save_freq=1):
        loss_function = nn.CrossEntropyLoss()

        # 为预训练模型设置分层学习率
        # 不同层使用不同的学习率，实现精细微调
        if hasattr(self.model, 'module'):
            # DataParallel情况下
            model = self.model.module
        else:
            # 普通情况
            model = self.model
        # 基础层（输入层和前几层）使用较小的学习率
        base_layers = [model.conv1, model.bn1, model.layer1, model.layer2, model.layer3]
        # 高级层（最后一个残差层和分类头）使用较大的学习率
        high_lr_layers = [model.layer4, model.fc]
        # 收集各层参数
        base_params = []
        for layer in base_layers:
            base_params.extend(list(layer.parameters()))
        high_lr_params = []
        for layer in high_lr_layers:
            high_lr_params.extend(list(layer.parameters()))
        # 分层学习率配置
        params = [
            {'params': base_params, 'lr': learning_rate * 0.01, 'weight_decay': 1e-4},
            {'params': high_lr_params, 'lr': learning_rate, 'weight_decay': 1e-4},
        ]
        optimizer = optim.Adam(params)
        for epoch_idx in range(1, epoch + 1):
            total_loss = 0.0
            total_correct = 0
            total_samples = 0

            self.model.train()
            for i_batch, (inputs, labels) in enumerate(self.train_loader, start=1):
                if torch.cuda.is_available():
                    inputs = inputs.cuda(non_blocking=True)
                    labels = labels.cuda(non_blocking=True)

                outputs = self.model(inputs)
                loss = loss_function(outputs, labels)

                optimizer.zero_grad()
                loss.backward()
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_correct += (predicted == labels).sum().item()
                total_samples += labels.size(0)

                if i_batch % batch_display == 0:
                    batch_acc = (predicted == labels).float().mean().item()
                    print(f"Epoch {epoch_idx}, Batch {i_batch}, Loss: {loss.item():.4f}, "
                          f"Batch Acc: {batch_acc:.4f}")

            # Epoch 统计
            avg_train_loss = total_loss / len(self.train_loader)
            train_acc = total_correct / total_samples
            self.train_losses.append(avg_train_loss)
            self.train_accuracies.append(train_acc)

            # 验证
            self.model.eval()
            correct = 0
            total = 0
            val_loss = 0.0
            with torch.no_grad():
                for inputs, labels in self.test_loader:
                    if torch.cuda.is_available():
                        inputs = inputs.cuda()
                        labels = labels.cuda()
                    outputs = self.model(inputs)
                    loss = loss_function(outputs, labels)
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            val_acc = correct / total
            avg_val_loss = val_loss / len(self.test_loader)
            self.val_accuracies.append(val_acc)
            self.val_losses.append(avg_val_loss)

            # 打印信息格式
            print(f"Epoch {epoch_idx} finished.")
            print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"  Test Loss: {avg_val_loss:.4f}, Test Acc: {val_acc:.4f}")

            # 保存最佳模型
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_val_loss = avg_val_loss
                # 保存最佳模型
                torch.save(self.model.state_dict(), os.path.join(os.path.dirname(self.save_path), "best_model.pkl"))
                print(f"  Best model saved! Best Val Acc: {self.best_val_acc:.4f}")

            # 按频率保存模型
            if epoch_idx % save_freq == 0:
                torch.save(self.model.state_dict(), self.save_path)

        # 训练完成后绘制曲线（包含所有轮次信息）
        self.plot_training_curves()

    def plot_training_curves(self):
        epochs = range(1, len(self.train_losses) + 1)

        plt.figure(figsize=(15, 5))

        # Loss 曲线
        plt.subplot(1, 3, 1)
        plt.plot(epochs, self.train_losses, label='Train Loss', color='red')
        plt.plot(epochs, self.val_losses, label='Validation Loss', color='orange')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True)
        plt.legend()

        # Accuracy 曲线
        plt.subplot(1, 3, 2)
        plt.plot(epochs, self.train_accuracies, label='Train Accuracy', color='blue')
        plt.plot(epochs, self.val_accuracies, label='Validation Accuracy', color='green')
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.grid(True)
        plt.legend()
        
        # 学习率曲线
        plt.subplot(1, 3, 3)
        plt.title('Best Validation Accuracy')
        plt.text(0.5, 0.5, f'Best Val Acc: {self.best_val_acc:.4f}', fontsize=12, ha='center', va='center')
        plt.text(0.5, 0.3, f'Best Val Loss: {self.best_val_loss:.4f}', fontsize=12, ha='center', va='center')
        plt.axis('off')

        # 保存图像
        plot_path = os.path.join(os.path.dirname(self.save_path), "training_curve.png")
        plt.tight_layout()
        plt.savefig(plot_path)
        print(f"Training curves saved to {plot_path}")
        plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train ResNet50 food classification model')
    parser.add_argument("--root-path", type=str, default="food-10_split/", help="root path of images")
    parser.add_argument("--model", type=str, choices=["resnet50"], default="resnet50", help="model name")
    parser.add_argument("--num-classes", type=int, default=10, help="number of classes (adjust based on your dataset)")
    parser.add_argument("--model-path", type=str, default="model/params.pkl", help="path to save model")
    parser.add_argument("--num-epoch", type=int, default=100, help="number of epoch")
    parser.add_argument("--lr", type=float, default=0.0005, help="learning rate")
    parser.add_argument("--batch-display", type=int, default=30, help="frequency of batch to display result")
    parser.add_argument("--save-freq", type=int, default=1, help="frequency to save model")
    parser.add_argument("--pretrained", type=int, default=1, help="Load pretrained model or not (1: yes, 0: no)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    args = parser.parse_args()
    
    print("Starting training mode...")
    
    trainCACD = Train(root_path=args.root_path, model_name=args.model, number_classes=args.num_classes,
                      path=args.model_path, loadPretrain=args.pretrained, batch_size=args.batch_size)
    trainCACD.start_train(epoch=args.num_epoch, learning_rate=args.lr,
                          batch_display=args.batch_display, save_freq=args.save_freq)