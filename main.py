import argparse
import torch
import numpy as np
import os
import time
from PIL import Image
import torchvision.transforms as transforms
import requests
from ResNet import resnet50

# ========== USDA API 配置（自动从环境变量读取） ==========
USDA_API_KEY = os.getenv("USDA_API_KEY", "ghD3pgLMp1rOduylYhdXoOPyearW1QG2oEPjJi9T")
if not USDA_API_KEY:
    print("⚠️ USDA API Key not found! Please set USDA_API_KEY environment variable.")
    print("👉 Get your free API key at: https://api.nal.usda.gov/food-api-docs")
    print("👉 Example: export USDA_API_KEY='your_api_key_here'")

USDA_BASE_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"


def get_nutrition_from_usda(food_name):
    # 通过USDA API获取食物营养数据（支持中英文）
    if not USDA_API_KEY:
        print(" USDA API Key not set. Cannot fetch nutrition data.")
        return None
    # 将下划线替换为空格，因为USDA数据库中的食物名称通常使用空格
    search_name = food_name.replace('_', ' ')
    params = {
        "query": search_name,
        "api_key": USDA_API_KEY,
        "pageSize": 1  # 只返回第一个匹配结果
    }
    try:
        print(f"   Searching USDA for: '{search_name}'")
        response = requests.get(USDA_BASE_URL, params=params)
        response.raise_for_status()
        data = response.json()

        if data.get("foods"):
            food = data["foods"][0]
            nutrients = food.get("foodNutrients", [])
            # 提取关键营养素（USDA的Nutrient ID）
            # 1008: Calories, 1003: Protein, 1004: Total Fat, 1005: Carbohydrate
            nutrition = {
                "name": food.get("description", food_name),
                "calories": next((n["value"] for n in nutrients if n["nutrientId"] == 1008), "N/A"),
                "protein": next((n["value"] for n in nutrients if n["nutrientId"] == 1003), "N/A"),
                "fat": next((n["value"] for n in nutrients if n["nutrientId"] == 1004), "N/A"),
                "carbs": next((n["value"] for n in nutrients if n["nutrientId"] == 1005), "N/A")
            }
            return nutrition
        else:
            print(f"   USDA API returned no data for '{food_name}'")
            return None

    except requests.exceptions.HTTPError as http_err:
        print(f"   HTTP error: {http_err}")
        return None
    except Exception as e:
        print(f"   Unexpected error: {str(e)}")
        return None


def format_nutrition_value(value):
    """格式化营养值，保留1位小数或显示N/A"""
    if value == "N/A":
        return "N/A"
    try:
        return f"{float(value):.1f}"
    except:
        return "N/A"


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Food classification and nutrition prediction')
    parser.add_argument("--model", type=str, choices=["resnet50"], default="resnet50", help="model name")
    parser.add_argument("--root-path", type=str, default="food-10_split/", help="root path of images (for class names)")
    parser.add_argument("--num-classes", type=int, default=10, help="number of classes (adjust based on your dataset)")
    parser.add_argument("--model-path", type=str, default="model/params.pkl", help="path to load trained model")
    args = parser.parse_args()
    print("Starting prediction mode...")
    
    # 从控制台获取图片路径
    while True:
        image_path = input("请输入要预测的图片路径: ").strip()
        if os.path.exists(image_path):
            break
        else:
            print(f"错误: 找不到图片文件 '{image_path}'，请重新输入。")
    
    # 加载模型
    if args.model == "resnet50":
        from torchvision import models
        from torchvision.models import ResNet50_Weights
        import torch.nn as nn
        
        # 使用与train.py相同的模型实现
        model = models.resnet50(weights=None)  # 不加载预训练权重，而是加载我们自己训练的权重
        num_ftrs = model.fc.in_features
        # 添加Dropout层，与train.py保持一致
        model.fc = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(num_ftrs, args.num_classes)
        )
    else:
        raise ValueError("Only resnet50 is supported currently.")

    # 加载预训练权重
    if os.path.exists(args.model_path):
        model.load_state_dict(torch.load(args.model_path, weights_only=True))
        print(f" Loaded model from {args.model_path}")
    else:
        print(f" Model file {args.model_path} not found. Please train a model first using 'python train.py'")
        exit(1)

    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()

    # 定义测试时增强(TTA)变换
    def get_tta_transforms():
        """增强的测试时增强变换"""
        tta_transforms = [
            # 基础变换（居中裁剪）
            transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
            # 水平翻转
            transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
            # 垂直翻转
            transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.RandomVerticalFlip(p=1.0),
                transforms.ToTensor(),transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
            # 轻微旋转
            transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.RandomRotation(degrees=10),
                transforms.ToTensor(),transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
            transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.RandomRotation(degrees=-10),
                transforms.ToTensor(),transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
            # 不同位置裁剪
            transforms.Compose([transforms.Resize(256),
                transforms.RandomResizedCrop(224, scale=(0.9, 1.0), ratio=(1.0, 1.0)),
                transforms.ToTensor(),transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
            # 不同尺寸裁剪
            transforms.Compose([transforms.Resize(256),transforms.Resize(224),transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]),
            # 翻转+旋转组合
            transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),
                transforms.RandomHorizontalFlip(p=1.0),transforms.RandomRotation(degrees=5),
                transforms.ToTensor(),transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        ]
        return tta_transforms

    # 实现测试时增强预测
    def predict_with_tta(model, image, tta_transforms):
        """使用测试时增强进行预测"""
        model.eval()
        outputs = []
        
        for transform in tta_transforms:
            transformed_image = transform(image).unsqueeze(0)
            if torch.cuda.is_available():
                transformed_image = transformed_image.cuda()
            
            with torch.no_grad():
                output = model(transformed_image)
                outputs.append(output)
        
        # 平均所有增强结果
        avg_output = torch.mean(torch.stack(outputs), dim=0)
        _, predicted = torch.max(avg_output.data, 1)
        
        return predicted, avg_output

    # 加载图像并进行TTA预测
    image = Image.open(image_path)
    tta_transforms = get_tta_transforms()
    predicted, _ = predict_with_tta(model, image, tta_transforms)

    # 获取菜品名称
    from torchvision.datasets import ImageFolder
    # 从训练数据文件夹结构获取类别名称
    train_dataset = ImageFolder(root=os.path.join(args.root_path, 'train'))
    class_to_name = {idx: name for idx, name in enumerate(train_dataset.classes)}
    food_name = class_to_name.get(predicted.item(), "unknown")

    # 获取营养信息
    print(f"\n Predicted food: '{food_name}'")
    print("=" * 50)

    # ===== 通过USDA API获取营养数据 =====
    start_time = time.time()
    nutrition_info = get_nutrition_from_usda(food_name)

    if nutrition_info:
        # 格式化显示
        print(f" USDA API returned nutrition data for '{nutrition_info['name']}'")
        print(f" API Response Time: {time.time() - start_time:.2f}s")
        print("=" * 50)
        print(f"Calories: {format_nutrition_value(nutrition_info['calories'])} kcal")
        print(f"Protein: {format_nutrition_value(nutrition_info['protein'])} g")
        print(f"Fat: {format_nutrition_value(nutrition_info['fat'])} g")
        print(f"Carbohydrates: {format_nutrition_value(nutrition_info['carbs'])} g")
        print("=" * 50)
    else:
        # 备用方案：使用默认值
        print(" USDA API failed. Using fallback values.")
        print("=" * 50)
        print("Calories: 250 kcal")
        print("Protein: 20 g")
        print("Fat: 15 g")
        print("Carbohydrates: 20 g")
        print("=" * 50)