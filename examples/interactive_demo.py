"""
Simple SLAM 交互式演示
提供交互式的SLAM系统体验
"""

import cv2
import numpy as np
import time
import os
import sys
import threading
from typing import Optional, Dict

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from slam_core import SimpleSLAM, create_camera_matrix
from visualization import SLAMVisualizer, FeatureVisualizer, MatplotlibVisualizer


class InteractiveSLAMDemo:
    """交互式SLAM演示类"""
    
    def __init__(self):
        """初始化演示系统"""
        # 创建相机内参矩阵
        self.camera_matrix = create_camera_matrix()
        
        # 创建SLAM系统
        self.slam = SimpleSLAM(self.camera_matrix)
        
        # 创建可视化器
        self.visualizer = SLAMVisualizer()
        self.feature_visualizer = FeatureVisualizer()
        self.matplotlib_visualizer = MatplotlibVisualizer()
        
        # 系统状态
        self.is_running = False
        self.current_mode = "idle"  # idle, camera, video, images
        self.frame_count = 0
        self.start_time = time.time()
        
        # 线程控制
        self.processing_thread = None
        self.stop_event = threading.Event()
        
        print("交互式SLAM演示系统初始化完成！")
    
    def show_main_menu(self):
        """显示主菜单"""
        while True:
            print("\n" + "=" * 60)
            print("Simple SLAM 交互式演示系统")
            print("=" * 60)
            print("1. 摄像头模式 - 实时SLAM")
            print("2. 视频文件模式 - 处理视频文件")
            print("3. 图像序列模式 - 处理图像文件夹")
            print("4. 系统状态查看")
            print("5. 重置系统")
            print("6. 保存结果")
            print("7. 退出")
            print("=" * 60)
            
            choice = input("请选择操作 (1-7): ").strip()
            
            if choice == '1':
                self.camera_mode()
            elif choice == '2':
                self.video_mode()
            elif choice == '3':
                self.images_mode()
            elif choice == '4':
                self.show_system_status()
            elif choice == '5':
                self.reset_system()
            elif choice == '6':
                self.save_results()
            elif choice == '7':
                print("退出系统")
                break
            else:
                print("无效选择，请重新输入")
    
    def camera_mode(self):
        """摄像头模式"""
        print("\n" + "-" * 40)
        print("摄像头模式")
        print("-" * 40)
        
        # 获取摄像头ID
        camera_id = input("请输入摄像头ID (默认0): ").strip()
        camera_id = int(camera_id) if camera_id else 0
        
        # 获取最大帧数
        max_frames = input("请输入最大帧数 (默认无限制): ").strip()
        max_frames = int(max_frames) if max_frames else None
        
        print(f"\n启动摄像头 {camera_id}...")
        print("操作说明:")
        print("  - 按 'q' 退出")
        print("  - 按 'r' 重置系统")
        print("  - 按 'p' 暂停/继续")
        print("  - 按 's' 保存当前状态")
        
        # 启动摄像头处理
        self._start_camera_processing(camera_id, max_frames)
    
    def video_mode(self):
        """视频文件模式"""
        print("\n" + "-" * 40)
        print("视频文件模式")
        print("-" * 40)
        
        # 获取视频文件路径
        video_path = input("请输入视频文件路径: ").strip()
        if not os.path.exists(video_path):
            print(f"视频文件不存在: {video_path}")
            return
        
        # 获取最大帧数
        max_frames = input("请输入最大帧数 (默认无限制): ").strip()
        max_frames = int(max_frames) if max_frames else None
        
        print(f"\n开始处理视频: {video_path}")
        print("操作说明:")
        print("  - 按 'q' 退出")
        print("  - 按 'r' 重置系统")
        print("  - 按 'p' 暂停/继续")
        print("  - 按 's' 保存当前状态")
        
        # 启动视频处理
        self._start_video_processing(video_path, max_frames)
    
    def images_mode(self):
        """图像序列模式"""
        print("\n" + "-" * 40)
        print("图像序列模式")
        print("-" * 40)
        
        # 获取图像目录路径
        image_dir = input("请输入图像目录路径: ").strip()
        if not os.path.exists(image_dir):
            print(f"图像目录不存在: {image_dir}")
            return
        
        # 获取最大图像数量
        max_images = input("请输入最大图像数量 (默认无限制): ").strip()
        max_images = int(max_images) if max_images else None
        
        print(f"\n开始处理图像目录: {image_dir}")
        print("操作说明:")
        print("  - 按 'q' 退出")
        print("  - 按 'r' 重置系统")
        print("  - 按 'p' 暂停/继续")
        print("  - 按 's' 保存当前状态")
        
        # 启动图像处理
        self._start_images_processing(image_dir, max_images)
    
    def _start_camera_processing(self, camera_id: int, max_frames: Optional[int]):
        """启动摄像头处理线程"""
        self.current_mode = "camera"
        self.stop_event.clear()
        
        # 创建处理线程
        self.processing_thread = threading.Thread(
            target=self._camera_processing_worker,
            args=(camera_id, max_frames)
        )
        self.processing_thread.start()
        
        # 等待线程完成
        self.processing_thread.join()
        self.current_mode = "idle"
    
    def _camera_processing_worker(self, camera_id: int, max_frames: Optional[int]):
        """摄像头处理工作线程"""
        # 打开摄像头
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"无法打开摄像头 {camera_id}")
            return
        
        # 设置摄像头参数
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("摄像头启动成功！")
        
        frame_count = 0
        paused = False
        
        try:
            while not self.stop_event.is_set():
                if not paused:
                    # 读取帧
                    ret, frame = cap.read()
                    if not ret:
                        print("无法读取摄像头帧")
                        break
                    
                    # 处理帧
                    result = self.process_frame(frame)
                    
                    # 更新计数
                    frame_count += 1
                    self.frame_count = frame_count
                    
                    # 显示结果
                    self._display_frame_result(frame, result)
                    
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
                    self.reset_slam()
                elif key == ord('p'):
                    paused = not paused
                    print(f"{'暂停' if paused else '继续'}")
                elif key == ord('s'):
                    print("保存当前状态")
                    self._save_current_state()
                
                # 控制帧率
                if not paused:
                    time.sleep(0.01)
        
        except Exception as e:
            print(f"摄像头处理错误: {e}")
        finally:
            cap.release()
            print("摄像头已关闭")
    
    def _start_video_processing(self, video_path: str, max_frames: Optional[int]):
        """启动视频处理线程"""
        self.current_mode = "video"
        self.stop_event.clear()
        
        # 创建处理线程
        self.processing_thread = threading.Thread(
            target=self._video_processing_worker,
            args=(video_path, max_frames)
        )
        self.processing_thread.start()
        
        # 等待线程完成
        self.processing_thread.join()
        self.current_mode = "idle"
    
    def _video_processing_worker(self, video_path: str, max_frames: Optional[int]):
        """视频处理工作线程"""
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
        
        frame_count = 0
        paused = False
        
        try:
            while not self.stop_event.is_set() and frame_count < max_frames:
                if not paused:
                    # 读取帧
                    ret, frame = cap.read()
                    if not ret:
                        print("视频结束")
                        break
                    
                    # 处理帧
                    result = self.process_frame(frame)
                    
                    # 更新计数
                    frame_count += 1
                    self.frame_count = frame_count
                    
                    # 显示进度
                    progress = frame_count / max_frames * 100
                    print(f"\r处理进度: {progress:.1f}% ({frame_count}/{max_frames})", end="")
                    
                    # 显示结果
                    self._display_frame_result(frame, result)
                
                # 检查按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n用户退出")
                    break
                elif key == ord('r'):
                    print("\n重置系统")
                    self.reset_slam()
                elif key == ord('p'):
                    paused = not paused
                    print(f"\n{'暂停' if paused else '继续'}")
                elif key == ord('s'):
                    print("\n保存当前状态")
                    self._save_current_state()
                
                # 控制帧率
                if not paused:
                    time.sleep(1.0 / fps)
        
        except Exception as e:
            print(f"\n视频处理错误: {e}")
        finally:
            cap.release()
            print(f"\n视频处理完成，共处理 {frame_count} 帧")
    
    def _start_images_processing(self, image_dir: str, max_images: Optional[int]):
        """启动图像处理线程"""
        self.current_mode = "images"
        self.stop_event.clear()
        
        # 创建处理线程
        self.processing_thread = threading.Thread(
            target=self._images_processing_worker,
            args=(image_dir, max_images)
        )
        self.processing_thread.start()
        
        # 等待线程完成
        self.processing_thread.join()
        self.current_mode = "idle"
    
    def _images_processing_worker(self, image_dir: str, max_images: Optional[int]):
        """图像处理工作线程"""
        # 获取图像文件列表
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        
        for file in os.listdir(image_dir):
            if any(file.lower().endswith(ext) for ext in image_extensions):
                image_files.append(os.path.join(image_dir, file))
        
        image_files.sort()
        
        if not image_files:
            print(f"在目录 {image_dir} 中没有找到图像文件")
            return
        
        print(f"找到 {len(image_files)} 张图像")
        
        if max_images is None:
            max_images = len(image_files)
        
        print(f"开始处理图像，最多处理 {max_images} 张...")
        
        image_count = 0
        paused = False
        
        try:
            for image_path in image_files[:max_images]:
                if self.stop_event.is_set():
                    break
                
                if not paused:
                    # 读取图像
                    frame = cv2.imread(image_path)
                    if frame is None:
                        print(f"无法读取图像: {image_path}")
                        continue
                    
                    # 处理图像
                    result = self.process_frame(frame)
                    
                    # 更新计数
                    image_count += 1
                    self.frame_count = image_count
                    
                    # 显示进度
                    progress = image_count / max_images * 100
                    print(f"\r处理进度: {progress:.1f}% ({image_count}/{max_images})", end="")
                    
                    # 显示结果
                    self._display_frame_result(frame, result)
                
                # 检查按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n用户退出")
                    break
                elif key == ord('r'):
                    print("\n重置系统")
                    self.reset_slam()
                elif key == ord('p'):
                    paused = not paused
                    print(f"\n{'暂停' if paused else '继续'}")
                elif key == ord('s'):
                    print("\n保存当前状态")
                    self._save_current_state()
                
                # 控制处理速度
                if not paused:
                    time.sleep(0.1)
        
        except Exception as e:
            print(f"\n图像处理错误: {e}")
        finally:
            print(f"\n图像处理完成，共处理 {image_count} 张图像")
    
    def process_frame(self, frame: np.ndarray):
        """处理单帧图像"""
        result = self.slam.process_frame(frame)
        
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
    
    def _display_frame_result(self, frame: np.ndarray, result: Dict):
        """显示帧处理结果"""
        # 获取系统状态
        slam_status = self.slam.get_system_status()
        
        # 更新可视化
        self.visualizer.update_trajectory(slam_status['current_pose'])
        self.matplotlib_visualizer.update_trajectory(slam_status['current_pose'])
        
        # 显示OpenCV可视化
        self.visualizer.show_visualization(slam_status, frame)
        
        # 更新Matplotlib可视化
        self.matplotlib_visualizer.plot_trajectory()
    
    def show_system_status(self):
        """显示系统状态"""
        print("\n" + "-" * 40)
        print("系统状态")
        print("-" * 40)
        
        status = self.slam.get_system_status()
        
        print(f"当前模式: {self.current_mode}")
        print(f"处理帧数: {self.frame_count}")
        print(f"关键帧数: {status['keyframes']}")
        print(f"地标点数: {status['landmarks']}")
        
        if 'pose_tracker' in status:
            pose_stats = status['pose_tracker']
            print(f"总移动距离: {pose_stats.get('total_distance', 0):.2f} 米")
            print(f"总旋转角度: {pose_stats.get('total_rotation', 0):.1f} 度")
            print(f"帧数: {pose_stats.get('frame_count', 0)}")
        
        print(f"运行时间: {time.time() - self.start_time:.2f} 秒")
        
        input("\n按回车键继续...")
    
    def reset_slam(self):
        """重置SLAM系统"""
        print("重置SLAM系统...")
        self.slam.reset()
        self.visualizer = SLAMVisualizer()
        self.matplotlib_visualizer = MatplotlibVisualizer()
        self.frame_count = 0
        self.start_time = time.time()
        print("系统已重置")
    
    def reset_system(self):
        """重置整个系统"""
        print("重置整个系统...")
        self.reset_slam()
        self.current_mode = "idle"
        self.stop_event.set()
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join()
        print("系统已完全重置")
    
    def _save_current_state(self):
        """保存当前状态"""
        try:
            # 创建输出目录
            output_dir = "output"
            os.makedirs(output_dir, exist_ok=True)
            
            # 保存轨迹图
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            trajectory_file = os.path.join(output_dir, f"trajectory_{timestamp}.png")
            self.matplotlib_visualizer.save_trajectory(trajectory_file)
            
            # 保存系统状态
            status_file = os.path.join(output_dir, f"slam_status_{timestamp}.txt")
            with open(status_file, 'w') as f:
                f.write("SLAM系统状态报告\n")
                f.write("=" * 50 + "\n")
                f.write(f"保存时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"处理时间: {time.time() - self.start_time:.2f} 秒\n")
                f.write(f"处理帧数: {self.frame_count}\n")
                f.write(f"当前模式: {self.current_mode}\n")
                
                stats = self.slam.get_system_status()
                f.write(f"关键帧数: {stats['keyframes']}\n")
                f.write(f"地标点数: {stats['landmarks']}\n")
                
                if 'pose_tracker' in stats:
                    pose_stats = stats['pose_tracker']
                    f.write(f"总移动距离: {pose_stats.get('total_distance', 0):.2f} 米\n")
                    f.write(f"总旋转角度: {pose_stats.get('total_rotation', 0):.1f} 度\n")
            
            print(f"状态已保存到: {output_dir}")
        
        except Exception as e:
            print(f"保存状态失败: {e}")
    
    def save_results(self):
        """保存最终结果"""
        print("保存最终结果...")
        self._save_current_state()
        
        # 保存轨迹图
        try:
            output_dir = "output"
            os.makedirs(output_dir, exist_ok=True)
            
            trajectory_file = os.path.join(output_dir, "final_trajectory.png")
            self.matplotlib_visualizer.save_trajectory(trajectory_file)
            
            print(f"最终轨迹图已保存到: {trajectory_file}")
        
        except Exception as e:
            print(f"保存轨迹图失败: {e}")
    
    def close(self):
        """关闭系统"""
        print("关闭系统...")
        self.stop_event.set()
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join()
        
        self.visualizer.close()
        self.matplotlib_visualizer.close()
        print("系统已关闭")


def main():
    """主函数"""
    print("Simple SLAM 交互式演示系统")
    
    # 创建演示系统
    demo = InteractiveSLAMDemo()
    
    try:
        # 显示主菜单
        demo.show_main_menu()
    
    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"发生错误: {e}")
    finally:
        demo.close()


if __name__ == "__main__":
    main() 