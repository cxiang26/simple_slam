"""
Simple SLAM 快速开始脚本
帮助用户快速上手SLAM系统
"""

import cv2
import numpy as np
import time
import os
import sys

# 添加当前目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from slam_core import SimpleSLAM, create_camera_matrix
from visualization import SLAMVisualizer, FeatureVisualizer


def quick_demo():
    """快速演示SLAM系统"""
    print("🚀 Simple SLAM 快速演示")
    print("=" * 50)
    
    # 1. 创建相机内参矩阵
    print("1. 创建相机内参矩阵...")
    camera_matrix = create_camera_matrix()
    print("✅ 相机内参矩阵创建完成")
    
    # 2. 初始化SLAM系统
    print("2. 初始化SLAM系统...")
    slam = SimpleSLAM(camera_matrix)
    print("✅ SLAM系统初始化完成")
    
    # 3. 创建可视化器
    print("3. 创建可视化器...")
    visualizer = SLAMVisualizer()
    feature_visualizer = FeatureVisualizer()
    print("✅ 可视化器创建完成")
    
    # 4. 创建测试图像
    print("4. 创建测试图像...")
    test_image = create_test_image()
    print("✅ 测试图像创建完成")
    
    # 5. 处理第一帧
    print("5. 处理第一帧...")
    result = slam.process_frame(test_image)
    print(f"✅ 第一帧处理完成，检测到 {len(result['keypoints'])} 个特征点")
    
    # 6. 显示特征点
    print("6. 显示特征点...")
    feature_img = feature_visualizer.visualize_features(
        test_image, result['keypoints'], "First Frame Features"
    )
    cv2.imshow("First Frame Features", feature_img)
    cv2.waitKey(2000)  # 显示2秒
    
    # 7. 模拟相机运动
    print("7. 模拟相机运动...")
    print("   创建合成运动数据...")
    
    # 创建简单的运动序列
    movements = []
    for i in range(5):
        # 向前移动
        t = np.array([0, 0, 0.1])
        R = np.eye(3)
        transform = np.eye(4)
        transform[:3, :3] = R
        transform[:3, 3] = t * (i + 1)
        movements.append(transform)
    
    print(f"   创建了 {len(movements)} 个合成运动")
    
    # 8. 处理运动序列
    print("8. 处理运动序列...")
    for i, movement in enumerate(movements):
        # 创建新的测试图像（简化处理）
        new_image = create_test_image()
        
        # 处理新帧
        result = slam.process_frame(new_image)
        
        if result['status'] == 'success':
            print(f"   帧 {i+1}: 成功处理，匹配 {len(result['matches'])} 个特征点")
            
            # 更新可视化
            slam_status = slam.get_system_status()
            visualizer.update_trajectory(slam_status['current_pose'])
            
            # 显示可视化结果
            vis_img = visualizer.create_visualization(slam_status, new_image)
            cv2.imshow("SLAM Visualization", vis_img)
            
            # 短暂显示
            cv2.waitKey(500)
        else:
            print(f"   帧 {i+1}: 处理失败 - {result['status']}")
    
    # 9. 显示最终结果
    print("9. 显示最终结果...")
    final_status = slam.get_system_status()
    print(f"✅ 演示完成！")
    print(f"   关键帧数: {final_status['keyframes']}")
    print(f"   地标点数: {final_status['landmarks']}")
    print(f"   总移动距离: {final_status['pose_tracker']['total_distance']:.2f} 米")
    print(f"   总旋转角度: {final_status['pose_tracker']['total_rotation']:.1f} 度")
    
    # 10. 等待用户查看
    print("\n🎯 演示完成！请查看可视化窗口")
    print("   按任意键退出...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    print("✅ 快速演示结束")


def create_test_image(size=(640, 480)):
    """创建测试图像"""
    # 创建棋盘格图案
    square_size = 40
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


def show_help():
    """显示帮助信息"""
    print("Simple SLAM 快速开始指南")
    print("=" * 50)
    print("这个脚本提供了SLAM系统的快速演示，帮助你理解基本概念。")
    print("")
    print("演示内容包括：")
    print("1. 相机内参矩阵创建")
    print("2. SLAM系统初始化")
    print("3. 特征点提取和可视化")
    print("4. 运动估计和位姿跟踪")
    print("5. 实时轨迹可视化")
    print("")
    print("使用方法：")
    print("python quick_start.py          # 运行快速演示")
    print("python quick_start.py --help   # 显示帮助信息")
    print("")
    print("学习建议：")
    print("1. 先运行演示，观察系统行为")
    print("2. 查看代码注释，理解每个步骤")
    print("3. 修改参数，观察影响")
    print("4. 尝试添加新功能")


def main():
    """主函数"""
    if len(sys.argv) > 1 and sys.argv[1] in ['--help', '-h', 'help']:
        show_help()
        return
    
    try:
        quick_demo()
    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"发生错误: {e}")
        print("请检查依赖包是否正确安装")
        print("运行: pip install -r requirements.txt")


if __name__ == "__main__":
    main() 