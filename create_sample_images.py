"""
创建示例图像
用于SLAM系统测试
"""

import cv2
import numpy as np
import os


def create_checkerboard_image(size=(640, 480), square_size=40):
    """创建棋盘格图像"""
    img = np.zeros((size[1], size[0]), dtype=np.uint8)
    
    for i in range(0, size[1], square_size):
        for j in range(0, size[0], square_size):
            if (i // square_size + j // square_size) % 2 == 0:
                img[i:i+square_size, j:j+square_size] = 255
    
    # 添加一些随机特征点
    np.random.seed(42)
    for _ in range(50):
        x = np.random.randint(0, size[0])
        y = np.random.randint(0, size[1])
        cv2.circle(img, (x, y), 3, 128, -1)
    
    return img


def create_geometric_image(size=(640, 480)):
    """创建几何图形图像"""
    img = np.zeros((size[1], size[0]), dtype=np.uint8)
    
    # 添加矩形
    cv2.rectangle(img, (100, 100), (200, 200), 255, -1)
    
    # 添加圆形
    cv2.circle(img, (400, 300), 50, 255, -1)
    
    # 添加线条
    cv2.line(img, (50, 50), (300, 400), 255, 3)
    
    # 添加三角形
    pts = np.array([[350, 100], [450, 100], [400, 200]], np.int32)
    cv2.fillPoly(img, [pts], 255)
    
    return img


def create_texture_image(size=(640, 480)):
    """创建纹理图像"""
    img = np.random.randint(0, 255, (size[1], size[0]), dtype=np.uint8)
    
    # 添加一些结构化的纹理
    for i in range(0, size[1], 20):
        for j in range(0, size[0], 20):
            cv2.circle(img, (j, i), 5, np.random.randint(0, 255), -1)
    
    return img


def create_gradient_image(size=(640, 480)):
    """创建渐变图像"""
    img = np.zeros((size[1], size[0]), dtype=np.uint8)
    
    # 创建径向渐变
    center_x, center_y = size[0] // 2, size[1] // 2
    max_radius = max(size[0], size[1]) // 2
    
    for y in range(size[1]):
        for x in range(size[0]):
            distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            intensity = int(255 * (1 - distance / max_radius))
            img[y, x] = max(0, min(255, intensity))
    
    return img


def main():
    """主函数"""
    # 创建输出目录
    output_dir = "data/sample_images"
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建不同类型的图像
    images = [
        ("checkerboard.png", create_checkerboard_image()),
        ("geometric.png", create_geometric_image()),
        ("texture.png", create_texture_image()),
        ("gradient.png", create_gradient_image()),
    ]
    
    print("创建示例图像...")
    
    for filename, image in images:
        filepath = os.path.join(output_dir, filename)
        cv2.imwrite(filepath, image)
        print(f"已创建: {filepath}")
    
    print(f"\n示例图像已保存到: {output_dir}")
    print("这些图像可以用于SLAM系统的测试")


if __name__ == "__main__":
    main() 