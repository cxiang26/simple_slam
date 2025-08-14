"""
Simple SLAM 基础演示
展示SLAM系统的基本功能
"""

import cv2
import numpy as np
import time
import os
import sys

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from slam_core import SimpleSLAM, create_camera_matrix
from visualization import SLAMVisualizer, FeatureVisualizer


def create_synthetic_movement():
    """
    创建合成运动数据，模拟相机移动
    返回一系列变换矩阵
    """
    movements = []
    
    # 向前移动
    for i in range(10):
        # 向前移动0.1米
        t = np.array([0, 0, 0.1])
        R = np.eye(3)  # 无旋转
        transform = np.eye(4)
        transform[:3, :3] = R
        transform[:3, 3] = t * (i + 1)
        movements.append(transform)
    
    # 向右移动
    for i in range(10):
        # 向右移动0.1米
        t = np.array([0.1, 0, 0])
        R = np.eye(3)  # 无旋转
        transform = np.eye(4)
        transform[:3, :3] = R
        transform[:3, 3] = np.array([0, 0, 1.0]) + t * (i + 1)
        movements.append(transform)
    
    # 旋转
    for i in range(10):
        # 绕Z轴旋转5度
        angle = np.radians(5 * (i + 1))
        R = np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1]
        ])
        transform = np.eye(4)
        transform[:3, :3] = R
        transform[:3, 3] = np.array([1.0, 0, 1.0])
        movements.append(transform)
    
    return movements


def create_test_image(size=(640, 480), pattern="checkerboard"):
    """
    创建测试图像
    
    Args:
        size: 图像大小
        pattern: 图案类型
    """
    if pattern == "checkerboard":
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
    
    elif pattern == "random":
        # 创建随机噪声图像
        img = np.random.randint(0, 255, (size[1], size[0]), dtype=np.uint8)
        
        # 添加一些几何形状
        cv2.rectangle(img, (100, 100), (200, 200), 255, -1)
        cv2.circle(img, (400, 300), 50, 255, -1)
        cv2.line(img, (50, 50), (300, 400), 255, 3)
    
    else:
        # 默认创建渐变图像
        img = np.zeros((size[1], size[0]), dtype=np.uint8)
        for i in range(size[1]):
            img[i, :] = int(255 * i / size[1])
    
    return img


def basic_slam_demo():
    """基础SLAM演示"""
    print("=" * 50)
    print("Simple SLAM 基础演示")
    print("=" * 50)
    
    # 创建相机内参矩阵
    camera_matrix = create_camera_matrix()
    print(f"相机内参矩阵:\n{camera_matrix}")
    
    # 创建SLAM系统
    slam = SimpleSLAM(camera_matrix)
    
    # 创建可视化器
    visualizer = SLAMVisualizer()
    feature_visualizer = FeatureVisualizer()
    
    # 创建合成运动
    movements = create_synthetic_movement()
    print(f"创建了 {len(movements)} 个合成运动")
    
    # 创建初始测试图像
    initial_image = create_test_image()
    
    # 处理第一帧
    print("\n处理第一帧...")
    result = slam.process_frame(initial_image)
    print(f"第一帧状态: {result['status']}")
    print(f"检测到 {len(result['keypoints'])} 个特征点")
    
    # 显示第一帧的特征点
    feature_img = feature_visualizer.visualize_features(
        initial_image, result['keypoints'], "First Frame Features"
    )
    cv2.imshow("First Frame Features", feature_img)
    cv2.waitKey(1000)
    
    # 模拟相机运动
    print("\n开始模拟相机运动...")
    for i, movement in enumerate(movements):
        # 创建新的测试图像（模拟相机移动后的图像）
        # 这里简化处理，实际应用中需要根据运动变换图像
        new_image = create_test_image()
        
        # 处理新帧
        result = slam.process_frame(new_image)
        
        if result['status'] == 'success':
            print(f"帧 {i+1}: 成功处理，匹配 {len(result['matches'])} 个特征点")
            
            # 更新可视化
            slam_status = slam.get_system_status()
            visualizer.update_trajectory(slam_status['current_pose'])
            
            # 显示可视化结果
            vis_img = visualizer.create_visualization(slam_status, new_image)
            cv2.imshow("SLAM Visualization", vis_img)
            
            # 显示特征匹配（每5帧显示一次）
            if i % 5 == 0 and len(result['matches']) > 0:
                # 创建匹配可视化
                matches_img = feature_visualizer.visualize_matches(
                    initial_image, new_image,
                    slam.current_keyframe['keypoints'],
                    result['keypoints'],
                    result['matches'],
                    f"Frame {i+1} Matches"
                )
                cv2.imshow("Feature Matches", matches_img)
        
        else:
            print(f"帧 {i+1}: 处理失败 - {result['status']}")
        
        # 检查按键
        key = cv2.waitKey(100) & 0xFF
        if key == ord('q'):
            print("用户退出")
            break
        elif key == ord('r'):
            print("重置系统")
            slam.reset()
            visualizer = SLAMVisualizer()
            break
        
        # 控制处理速度
        time.sleep(0.1)
    
    # 显示最终结果
    print("\n演示完成！")
    final_status = slam.get_system_status()
    print(f"最终状态:")
    print(f"  关键帧数: {final_status['keyframes']}")
    print(f"  地标点数: {final_status['landmarks']}")
    print(f"  总移动距离: {final_status['pose_tracker']['total_distance']:.2f} 米")
    print(f"  总旋转角度: {final_status['pose_tracker']['total_rotation']:.1f} 度")
    
    # 等待用户查看结果
    print("\n按任意键退出...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def feature_extraction_demo():
    """特征提取演示"""
    print("\n" + "=" * 50)
    print("特征提取演示")
    print("=" * 50)
    
    # 创建测试图像
    test_image = create_test_image(pattern="checkerboard")
    
    # 创建特征提取器
    from slam_core import FeatureExtractor
    extractor = FeatureExtractor(max_features=500)
    
    # 提取特征
    keypoints, descriptors = extractor.extract_features(test_image)
    
    print(f"检测到 {len(keypoints)} 个特征点")
    print(f"特征描述子形状: {descriptors.shape if descriptors is not None else 'None'}")
    
    # 可视化特征点
    feature_img = extractor.visualize_features(test_image, keypoints)
    
    # 显示结果
    cv2.imshow("Feature Extraction Demo", feature_img)
    cv2.putText(feature_img, f"Features: {len(keypoints)}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    print("按任意键继续...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def motion_estimation_demo():
    """运动估计演示"""
    print("\n" + "=" * 50)
    print("运动估计演示")
    print("=" * 50)
    
    # 创建两个测试图像
    img1 = create_test_image(pattern="checkerboard")
    img2 = create_test_image(pattern="checkerboard")
    
    # 创建特征提取器和匹配器
    from slam_core import FeatureExtractor, FeatureMatcher
    extractor = FeatureExtractor(max_features=300)
    matcher = FeatureMatcher(match_ratio=0.75)
    
    # 提取特征
    kp1, desc1 = extractor.extract_features(img1)
    kp2, desc2 = extractor.extract_features(img2)
    
    print(f"图像1: {len(kp1)} 个特征点")
    print(f"图像2: {len(kp2)} 个特征点")
    
    # 特征匹配
    matches = matcher.match_features(desc1, desc2)
    print(f"匹配到 {len(matches)} 个特征点对")
    
    # 可视化匹配结果
    matches_img = matcher.visualize_matches(img1, img2, kp1, kp2, matches)
    
    # 显示结果
    cv2.imshow("Motion Estimation Demo", matches_img)
    cv2.putText(matches_img, f"Matches: {len(matches)}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    print("按任意键继续...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    """主函数"""
    print("Simple SLAM 基础演示程序")
    print("选择演示内容:")
    print("1. 完整SLAM演示")
    print("2. 特征提取演示")
    print("3. 运动估计演示")
    print("4. 全部演示")
    print("5. 退出")
    
    choice = input("请输入选择 (1-5): ").strip()
    
    if choice == '1':
        basic_slam_demo()
    elif choice == '2':
        feature_extraction_demo()
    elif choice == '3':
        motion_estimation_demo()
    elif choice == '4':
        feature_extraction_demo()
        motion_estimation_demo()
        basic_slam_demo()
    elif choice == '5':
        print("退出程序")
        return
    else:
        print("无效选择，运行完整演示")
        basic_slam_demo()


if __name__ == "__main__":
    main() 