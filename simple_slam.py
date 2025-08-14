"""
Simple SLAM 主程序
整合所有模块，提供完整的SLAM系统
"""

import cv2
import numpy as np
import time
import os
from typing import Optional, Dict

from slam_core import SimpleSLAM, create_camera_matrix
from visualization import SLAMVisualizer, FeatureVisualizer, MatplotlibVisualizer


class SimpleSLAMSystem:
    """简单SLAM系统主类"""
    
    def __init__(self, camera_matrix: Optional[np.ndarray] = None):
        """
        初始化SLAM系统
        
        Args:
            camera_matrix: 相机内参矩阵，如果为None则使用默认值
        """
        # 如果没有提供相机矩阵，使用默认值
        if camera_matrix is None:
            camera_matrix = create_camera_matrix()
        
        # 初始化SLAM核心
        self.slam = SimpleSLAM(camera_matrix)
        
        # 初始化可视化器
        self.visualizer = SLAMVisualizer()
        self.feature_visualizer = FeatureVisualizer()
        self.matplotlib_visualizer = MatplotlibVisualizer()
        
        # 系统状态
        self.is_running = False
        self.frame_count = 0
        self.start_time = time.time()
        
        print("Simple SLAM 系统初始化完成！")
        print("相机内参矩阵:")
        print(camera_matrix)
    
    def process_image(self, image: np.ndarray, depth: Optional[np.ndarray] = None) -> Dict:
        """
        处理单张图像
        
        Args:
            image: 输入图像
            depth: 深度图（可选）
            
        Returns:
            处理结果
        """
        # 处理图像
        result = self.slam.process_frame(image, depth)
        
        # 更新可视化
        if result['status'] == 'success':
            # 更新轨迹
            self.visualizer.update_trajectory(result['pose'])
            self.matplotlib_visualizer.update_trajectory(result['pose'])
            
            # 判断是否为关键帧
            is_keyframe = len(self.slam.keyframes) > 0 and self.slam.current_keyframe is not None
            if is_keyframe:
                self.visualizer.update_trajectory(result['pose'], is_keyframe=True)
                self.matplotlib_visualizer.update_trajectory(result['pose'], is_keyframe=True)
        
        return result
    
    def run_with_camera(self, camera_id: int = 0, max_frames: Optional[int] = None):
        """
        使用摄像头运行SLAM
        
        Args:
            camera_id: 摄像头ID
            max_frames: 最大帧数，None表示无限运行
        """
        print(f"启动摄像头 {camera_id}...")
        
        # 打开摄像头
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"无法打开摄像头 {camera_id}")
            return
        
        # 设置摄像头参数
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("摄像头启动成功！按 'q' 退出，按 'r' 重置系统")
        
        self.is_running = True
        frame_count = 0
        
        try:
            while self.is_running:
                # 读取帧
                ret, frame = cap.read()
                if not ret:
                    print("无法读取摄像头帧")
                    break
                
                # 处理帧
                result = self.process_image(frame)
                
                # 更新帧计数
                frame_count += 1
                self.frame_count = frame_count
                
                # 显示结果
                self._display_results(frame, result)
                
                # 检查是否达到最大帧数
                if max_frames is not None and frame_count >= max_frames:
                    print(f"已达到最大帧数: {max_frames}")
                    break
                
                # 检查按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("用户退出")
                    break
                elif key == ord('r'):
                    print("重置系统")
                    self.reset()
                
                # 控制帧率
                time.sleep(0.01)
        
        except KeyboardInterrupt:
            print("用户中断")
        finally:
            cap.release()
            self.is_running = False
            print("摄像头已关闭")
    
    def run_with_video(self, video_path: str, max_frames: Optional[int] = None):
        """
        使用视频文件运行SLAM
        
        Args:
            video_path: 视频文件路径
            max_frames: 最大帧数，None表示处理所有帧
        """
        print(f"打开视频文件: {video_path}")
        
        # 打开视频文件
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"无法打开视频文件: {video_path}")
            return
        
        # 获取视频信息
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"视频信息: {total_frames} 帧, {fps:.2f} FPS")
        
        if max_frames is None:
            max_frames = total_frames
        
        print(f"开始处理视频，最多处理 {max_frames} 帧...")
        print("按 'q' 退出，按 'r' 重置系统，按 'p' 暂停/继续")
        
        self.is_running = True
        frame_count = 0
        paused = False
        
        try:
            while self.is_running and frame_count < max_frames:
                if not paused:
                    # 读取帧
                    ret, frame = cap.read()
                    if not ret:
                        print("视频结束")
                        break
                    
                    # 处理帧
                    result = self.process_image(frame)
                    
                    # 更新帧计数
                    frame_count += 1
                    self.frame_count = frame_count
                    
                    # 显示进度
                    progress = frame_count / max_frames * 100
                    print(f"\r处理进度: {progress:.1f}% ({frame_count}/{max_frames})", end="")
                    
                    # 显示结果
                    self._display_results(frame, result)
                
                # 检查按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n用户退出")
                    break
                elif key == ord('r'):
                    print("\n重置系统")
                    self.reset()
                elif key == ord('p'):
                    paused = not paused
                    print(f"\n{'暂停' if paused else '继续'}")
                
                # 控制帧率
                if not paused:
                    time.sleep(1.0 / fps)
        
        except KeyboardInterrupt:
            print("\n用户中断")
        finally:
            cap.release()
            self.is_running = False
            print(f"\n视频处理完成，共处理 {frame_count} 帧")
    
    def run_with_images(self, image_dir: str, max_images: Optional[int] = None):
        """
        使用图像序列运行SLAM
        
        Args:
            image_dir: 图像目录路径
            max_images: 最大图像数量，None表示处理所有图像
        """
        print(f"打开图像目录: {image_dir}")
        
        # 获取图像文件列表
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        
        for file in os.listdir(image_dir):
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(image_dir, file))
        
        image_files.sort()  # 按文件名排序
        
        if not image_files:
            print(f"在目录 {image_dir} 中没有找到图像文件")
            return
        
        print(f"找到 {len(image_files)} 张图像")
        
        if max_images is None:
            max_images = len(image_files)
        
        print(f"开始处理图像，最多处理 {max_images} 张...")
        print("按 'q' 退出，按 'r' 重置系统，按 'p' 暂停/继续")
        
        self.is_running = True
        image_count = 0
        paused = False
        
        try:
            for i, image_path in enumerate(image_files[:max_images]):
                if not self.is_running:
                    break
                
                if not paused:
                    # 读取图像
                    frame = cv2.imread(image_path)
                    if frame is None:
                        print(f"无法读取图像: {image_path}")
                        continue
                    
                    # 处理图像
                    result = self.process_image(frame)
                    
                    # 更新计数
                    image_count += 1
                    self.frame_count = image_count
                    
                    # 显示进度
                    progress = image_count / max_images * 100
                    print(f"\r处理进度: {progress:.1f}% ({image_count}/{max_images})", end="")
                    
                    # 显示结果
                    self._display_results(frame, result)
                
                # 检查按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n用户退出")
                    break
                elif key == ord('r'):
                    print("\n重置系统")
                    self.reset()
                elif key == ord('p'):
                    paused = not paused
                    print(f"\n{'暂停' if paused else '继续'}")
                
                # 控制处理速度
                if not paused:
                    time.sleep(0.1)
        
        except KeyboardInterrupt:
            print("\n用户中断")
        finally:
            self.is_running = False
            print(f"\n图像处理完成，共处理 {image_count} 张图像")
    
    def _display_results(self, frame: np.ndarray, result: Dict):
        """显示处理结果"""
        # 获取系统状态
        slam_status = self.slam.get_system_status()
        
        # 更新可视化
        self.visualizer.update_trajectory(slam_status['current_pose'])
        self.matplotlib_visualizer.update_trajectory(slam_status['current_pose'])
        
        # 显示OpenCV可视化
        key = self.visualizer.show_visualization(slam_status, frame)
        
        # 更新Matplotlib可视化
        self.matplotlib_visualizer.plot_trajectory()
        
        # 处理按键
        if key == ord('q'):
            self.is_running = False
        elif key == ord('r'):
            self.reset()
    
    def reset(self):
        """重置系统"""
        print("重置SLAM系统...")
        self.slam.reset()
        self.visualizer = SLAMVisualizer()
        self.matplotlib_visualizer = MatplotlibVisualizer()
        self.frame_count = 0
        self.start_time = time.time()
        print("系统已重置")
    
    def save_results(self, output_dir: str = "output"):
        """保存结果"""
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存轨迹图
        trajectory_file = os.path.join(output_dir, "trajectory.png")
        self.matplotlib_visualizer.save_trajectory(trajectory_file)
        
        # 保存系统状态
        status_file = os.path.join(output_dir, "slam_status.txt")
        with open(status_file, 'w') as f:
            f.write("SLAM系统状态报告\n")
            f.write("=" * 50 + "\n")
            f.write(f"处理时间: {time.time() - self.start_time:.2f} 秒\n")
            f.write(f"处理帧数: {self.frame_count}\n")
            f.write(f"关键帧数: {len(self.slam.keyframes)}\n")
            f.write(f"地标点数: {len(self.slam.landmarks)}\n")
            
            stats = self.slam.get_system_status()
            if 'pose_tracker' in stats:
                pose_stats = stats['pose_tracker']
                f.write(f"总移动距离: {pose_stats.get('total_distance', 0):.2f} 米\n")
                f.write(f"总旋转角度: {pose_stats.get('total_rotation', 0):.1f} 度\n")
        
        print(f"结果已保存到目录: {output_dir}")
    
    def close(self):
        """关闭系统"""
        self.is_running = False
        self.visualizer.close()
        self.matplotlib_visualizer.close()
        print("SLAM系统已关闭")


def main():
    """主函数"""
    print("Simple SLAM 系统")
    print("=" * 50)
    
    # 创建SLAM系统
    slam_system = SimpleSLAMSystem()
    
    try:
        # 选择运行模式
        print("\n请选择运行模式:")
        print("1. 摄像头模式")
        print("2. 视频文件模式")
        print("3. 图像序列模式")
        print("4. 退出")
        
        choice = input("请输入选择 (1-4): ").strip()
        
        if choice == '1':
            # 摄像头模式
            camera_id = input("请输入摄像头ID (默认0): ").strip()
            camera_id = int(camera_id) if camera_id else 0
            
            max_frames = input("请输入最大帧数 (默认无限制): ").strip()
            max_frames = int(max_frames) if max_frames else None
            
            slam_system.run_with_camera(camera_id, max_frames)
        
        elif choice == '2':
            # 视频文件模式
            video_path = input("请输入视频文件路径: ").strip()
            if not os.path.exists(video_path):
                print(f"视频文件不存在: {video_path}")
                return
            
            max_frames = input("请输入最大帧数 (默认无限制): ").strip()
            max_frames = int(max_frames) if max_frames else None
            
            slam_system.run_with_video(video_path, max_frames)
        
        elif choice == '3':
            # 图像序列模式
            image_dir = input("请输入图像目录路径: ").strip()
            if not os.path.exists(image_dir):
                print(f"图像目录不存在: {image_dir}")
                return
            
            max_images = input("请输入最大图像数量 (默认无限制): ").strip()
            max_images = int(max_images) if max_images else None
            
            slam_system.run_with_images(image_dir, max_images)
        
        elif choice == '4':
            print("退出系统")
            return
        
        else:
            print("无效选择")
            return
        
        # 保存结果
        save_choice = input("\n是否保存结果? (y/n): ").strip().lower()
        if save_choice in ['y', 'yes']:
            slam_system.save_results()
    
    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"发生错误: {e}")
    finally:
        slam_system.close()


if __name__ == "__main__":
    main() 