"""
Simple SLAM 可视化模块
用于显示SLAM系统的轨迹、地图、特征点等信息
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from typing import List, Dict, Optional
import math


class SLAMVisualizer:
    """SLAM可视化器 - 显示SLAM系统的各种信息"""
    
    def __init__(self, window_size: tuple = (1200, 800)):
        """
        初始化可视化器
        
        Args:
            window_size: 窗口大小 (宽度, 高度)
        """
        self.window_size = window_size
        
        # 创建窗口
        cv2.namedWindow('SLAM Visualization', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('SLAM Visualization', window_size[0], window_size[1])
        
        # 颜色定义
        self.colors = {
            'trajectory': (0, 255, 0),      # 绿色 - 轨迹
            'current_pose': (0, 0, 255),    # 红色 - 当前位置
            'keyframes': (255, 0, 0),       # 蓝色 - 关键帧
            'landmarks': (255, 255, 0),     # 青色 - 地标点
            'text': (255, 255, 255),        # 白色 - 文字
            'background': (0, 0, 0)         # 黑色 - 背景
        }
        
        # 轨迹历史
        self.trajectory_points = []
        self.keyframe_positions = []
        
        # 统计信息
        self.frame_count = 0
        self.fps_history = []
        
    def update_trajectory(self, pose: np.ndarray, is_keyframe: bool = False):
        """
        更新轨迹信息
        
        Args:
            pose: 相机位姿矩阵
            is_keyframe: 是否为关键帧
        """
        # 提取位置信息
        position = pose[:3, 3]
        self.trajectory_points.append(position.copy())
        
        if is_keyframe:
            self.keyframe_positions.append(position.copy())
        
        # 保持轨迹长度在合理范围内
        if len(self.trajectory_points) > 1000:
            self.trajectory_points = self.trajectory_points[-1000:]
        
        if len(self.keyframe_positions) > 100:
            self.keyframe_positions = self.keyframe_positions[-100:]
    
    def draw_trajectory(self, canvas: np.ndarray) -> np.ndarray:
        """
        在画布上绘制轨迹
        
        Args:
            canvas: 输入画布
            
        Returns:
            绘制了轨迹的画布
        """
        if len(self.trajectory_points) < 2:
            return canvas
        
        # 计算轨迹的边界
        points = np.array(self.trajectory_points)
        min_vals = np.min(points, axis=0)
        max_vals = np.max(points, axis=0)
        
        # 计算缩放因子，使轨迹适合画布
        scale = min(canvas.shape[0] / (max_vals[1] - min_vals[1] + 1),
                   canvas.shape[1] / (max_vals[0] - min_vals[0] + 1)) * 0.8
        
        # 绘制轨迹线
        for i in range(1, len(self.trajectory_points)):
            pt1 = self.trajectory_points[i-1]
            pt2 = self.trajectory_points[i]
            
            # 转换到画布坐标
            x1 = int((pt1[0] - min_vals[0]) * scale + canvas.shape[1] * 0.1)
            y1 = int((pt1[1] - min_vals[1]) * scale + canvas.shape[0] * 0.1)
            x2 = int((pt2[0] - min_vals[0]) * scale + canvas.shape[1] * 0.1)
            y2 = int((pt2[1] - min_vals[1]) * scale + canvas.shape[0] * 0.1)
            
            # 绘制轨迹线
            cv2.line(canvas, (x1, y1), (x2, y2), self.colors['trajectory'], 2)
        
        # 绘制关键帧位置
        for i, pos in enumerate(self.keyframe_positions):
            x = int((pos[0] - min_vals[0]) * scale + canvas.shape[1] * 0.1)
            y = int((pos[1] - min_vals[1]) * scale + canvas.shape[0] * 0.1)
            
            # 绘制关键帧标记
            cv2.circle(canvas, (x, y), 5, self.colors['keyframes'], -1)
            
            # 标注关键帧编号
            cv2.putText(canvas, f'KF{i}', (x+10, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
        
        # 绘制当前位置
        if len(self.trajectory_points) > 0:
            current_pos = self.trajectory_points[-1]
            x = int((current_pos[0] - min_vals[0]) * scale + canvas.shape[1] * 0.1)
            y = int((current_pos[1] - min_vals[1]) * scale + canvas.shape[0] * 0.1)
            
            # 绘制当前位置标记
            cv2.circle(canvas, (x, y), 8, self.colors['current_pose'], -1)
            cv2.putText(canvas, 'Current', (x+10, y+10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text'], 1)
        
        return canvas
    
    def draw_statistics(self, canvas: np.ndarray, stats: Dict) -> np.ndarray:
        """
        在画布上绘制统计信息
        
        Args:
            canvas: 输入画布
            stats: 统计信息字典
            
        Returns:
            绘制了统计信息的画布
        """
        # 计算FPS
        self.frame_count += 1
        if len(self.fps_history) > 0:
            fps = 1.0 / (cv2.getTickCount() / cv2.getTickFrequency() - self.fps_history[-1])
        else:
            fps = 0.0
        
        self.fps_history.append(cv2.getTickCount() / cv2.getTickFrequency())
        if len(self.fps_history) > 30:
            self.fps_history = self.fps_history[-30:]
        
        # 绘制统计信息
        y_offset = 30
        line_height = 25
        
        # FPS
        cv2.putText(canvas, f'FPS: {fps:.1f}', (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text'], 2)
        y_offset += line_height
        
        # 总距离
        if 'total_distance' in stats:
            cv2.putText(canvas, f'Total Distance: {stats["total_distance"]:.2f}m', 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text'], 2)
            y_offset += line_height
        
        # 总旋转
        if 'total_rotation' in stats:
            cv2.putText(canvas, f'Total Rotation: {stats["total_rotation"]:.1f}deg', 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text'], 2)
            y_offset += line_height
        
        # 帧数
        if 'frame_count' in stats:
            cv2.putText(canvas, f'Frame Count: {stats["frame_count"]}', 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text'], 2)
            y_offset += line_height
        
        # 关键帧数量
        if 'keyframes' in stats:
            cv2.putText(canvas, f'Keyframes: {stats["keyframes"]}', 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text'], 2)
            y_offset += line_height
        
        # 地标点数量
        if 'landmarks' in stats:
            cv2.putText(canvas, f'Landmarks: {stats["landmarks"]}', 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text'], 2)
        
        return canvas
    
    def draw_3d_pose(self, canvas: np.ndarray, pose: np.ndarray) -> np.ndarray:
        """
        在画布上绘制3D位姿信息
        
        Args:
            canvas: 输入画布
            pose: 位姿矩阵
            
        Returns:
            绘制了位姿信息的画布
        """
        # 提取位置和旋转信息
        position = pose[:3, 3]
        rotation = pose[:3, :3]
        
        # 计算欧拉角
        euler_angles = self._rotation_matrix_to_euler(rotation)
        
        # 绘制位置信息
        y_offset = canvas.shape[0] - 120
        line_height = 20
        
        cv2.putText(canvas, f'Position: X={position[0]:.2f}, Y={position[1]:.2f}, Z={position[2]:.2f}', 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 1)
        y_offset += line_height
        
        cv2.putText(canvas, f'Rotation: Roll={euler_angles[0]:.1f}, Pitch={euler_angles[1]:.1f}, Yaw={euler_angles[2]:.1f}', 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 1)
        
        return canvas
    
    def _rotation_matrix_to_euler(self, R: np.ndarray) -> List[float]:
        """
        将旋转矩阵转换为欧拉角
        
        Args:
            R: 3x3旋转矩阵
            
        Returns:
            欧拉角列表 [roll, pitch, yaw]（度）
        """
        # 提取欧拉角
        sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
        singular = sy < 1e-6
        
        if not singular:
            x = math.atan2(R[2, 1], R[2, 2])
            y = math.atan2(-R[2, 0], sy)
            z = math.atan2(R[1, 0], R[0, 0])
        else:
            x = math.atan2(-R[1, 2], R[1, 1])
            y = math.atan2(-R[2, 0], sy)
            z = 0
        
        # 转换为度
        return [math.degrees(angle) for angle in [x, y, z]]
    
    def create_visualization(self, slam_status: Dict, current_frame: Optional[np.ndarray] = None) -> np.ndarray:
        """
        创建完整的可视化图像
        
        Args:
            slam_status: SLAM系统状态
            current_frame: 当前帧图像（可选）
            
        Returns:
            可视化图像
        """
        # 创建画布
        canvas = np.zeros((self.window_size[1], self.window_size[0], 3), dtype=np.uint8)
        canvas[:] = self.colors['background']
        
        # 绘制轨迹
        canvas = self.draw_trajectory(canvas)
        
        # 绘制统计信息
        if 'pose_tracker' in slam_status:
            canvas = self.draw_statistics(canvas, slam_status['pose_tracker'])
        
        # 绘制位姿信息
        if 'current_pose' in slam_status:
            canvas = self.draw_3d_pose(canvas, slam_status['current_pose'])
        
        # 如果有当前帧，在右侧显示
        if current_frame is not None:
            # 调整图像大小
            frame_height = int(self.window_size[1] * 0.6)
            frame_width = int(frame_height * current_frame.shape[1] / current_frame.shape[0])
            
            if frame_width > self.window_size[0] * 0.4:
                frame_width = int(self.window_size[0] * 0.4)
                frame_height = int(frame_width * current_frame.shape[0] / current_frame.shape[1])
            
            # 调整图像大小
            resized_frame = cv2.resize(current_frame, (frame_width, frame_height))
            
            # 放置到右侧
            x_offset = self.window_size[0] - frame_width - 20
            y_offset = 20
            
            # 确保不超出边界
            if x_offset >= 0 and y_offset >= 0:
                canvas[y_offset:y_offset+frame_height, x_offset:x_offset+frame_width] = resized_frame
        
        return canvas
    
    def show_visualization(self, slam_status: Dict, current_frame: Optional[np.ndarray] = None):
        """
        显示可视化结果
        
        Args:
            slam_status: SLAM系统状态
            current_frame: 当前帧图像（可选）
        """
        # 创建可视化图像
        vis_image = self.create_visualization(slam_status, current_frame)
        
        # 显示图像
        cv2.imshow('SLAM Visualization', vis_image)
        
        # 等待按键
        key = cv2.waitKey(1)
        return key
    
    def close(self):
        """关闭可视化窗口"""
        cv2.destroyAllWindows()


class FeatureVisualizer:
    """特征可视化器 - 显示特征点和匹配结果"""
    
    def __init__(self):
        """初始化特征可视化器"""
        pass
    
    def visualize_features(self, image: np.ndarray, keypoints: List, 
                          title: str = "Features") -> np.ndarray:
        """
        可视化特征点
        
        Args:
            image: 输入图像
            keypoints: 特征点列表
            title: 窗口标题
            
        Returns:
            标注了特征点的图像
        """
        # 绘制特征点
        result = cv2.drawKeypoints(image, keypoints, None, 
                                 flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        
        # 添加标题
        cv2.putText(result, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return result
    
    def visualize_matches(self, img1: np.ndarray, img2: np.ndarray, 
                         kp1: List, kp2: List, matches: List, 
                         title: str = "Feature Matches") -> np.ndarray:
        """
        可视化特征匹配
        
        Args:
            img1: 第一帧图像
            img2: 第二帧图像
            kp1: 第一帧特征点
            kp2: 第二帧特征点
            matches: 匹配结果
            title: 窗口标题
            
        Returns:
            显示匹配结果的图像
        """
        # 绘制匹配结果
        result = cv2.drawMatches(img1, kp1, img2, kp2, matches, None,
                               flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        
        # 添加标题
        cv2.putText(result, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return result


class MatplotlibVisualizer:
    """Matplotlib可视化器 - 用于绘制轨迹和地图"""
    
    def __init__(self):
        """初始化Matplotlib可视化器"""
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        self.trajectory_line = None
        self.keyframe_points = None
        self.current_point = None
        
        # 设置坐标轴
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_title('SLAM Trajectory')
        self.ax.grid(True)
        self.ax.axis('equal')
        
        # 初始化数据
        self.x_data = []
        self.y_data = []
        self.keyframe_x = []
        self.keyframe_y = []
    
    def update_trajectory(self, pose: np.ndarray, is_keyframe: bool = False):
        """
        更新轨迹数据
        
        Args:
            pose: 相机位姿
            is_keyframe: 是否为关键帧
        """
        position = pose[:3, 3]
        self.x_data.append(position[0])
        self.y_data.append(position[1])
        
        if is_keyframe:
            self.keyframe_x.append(position[0])
            self.keyframe_y.append(position[1])
        
        # 保持数据量在合理范围内
        if len(self.x_data) > 1000:
            self.x_data = self.x_data[-1000:]
            self.y_data = self.y_data[-1000:]
        
        if len(self.keyframe_x) > 100:
            self.keyframe_x = self.keyframe_x[-100:]
            self.keyframe_y = self.keyframe_y[-100:]
    
    def plot_trajectory(self):
        """绘制轨迹"""
        # 清除之前的图形
        self.ax.clear()
        
        # 绘制轨迹线
        if len(self.x_data) > 1:
            self.ax.plot(self.x_data, self.y_data, 'g-', linewidth=2, label='Trajectory')
        
        # 绘制关键帧点
        if len(self.keyframe_x) > 0:
            self.ax.scatter(self.keyframe_x, self.keyframe_y, c='red', s=50, 
                           marker='o', label='Keyframes')
        
        # 绘制当前位置
        if len(self.x_data) > 0:
            self.ax.scatter(self.x_data[-1], self.y_data[-1], c='blue', s=100, 
                           marker='*', label='Current Position')
        
        # 设置坐标轴
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_title('SLAM Trajectory')
        self.ax.grid(True)
        self.ax.axis('equal')
        self.ax.legend()
        
        # 刷新显示
        plt.pause(0.01)
    
    def save_trajectory(self, filename: str):
        """
        保存轨迹图
        
        Args:
            filename: 文件名
        """
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"轨迹图已保存到: {filename}")
    
    def close(self):
        """关闭图形"""
        plt.close(self.fig) 