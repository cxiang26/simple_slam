"""
Simple SLAM 核心模块
包含SLAM的基本功能：特征提取、匹配、运动估计、位姿更新等
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import math


class FeatureExtractor:
    """特征提取器 - 从图像中提取关键特征点"""
    
    def __init__(self, max_features: int = 1000):
        """
        初始化特征提取器
        
        Args:
            max_features: 最大特征点数量
        """
        self.max_features = max_features
        # 使用ORB特征检测器（快速、旋转不变）
        self.orb = cv2.ORB_create(
            nfeatures=max_features,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=31,
            firstLevel=0,
            WTA_K=2,
            patchSize=31,
            fastThreshold=20
        )
    
    def extract_features(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        从图像中提取特征点和描述子
        
        Args:
            image: 输入图像（灰度图）
            
        Returns:
            keypoints: 特征点列表
            descriptors: 特征描述子
        """
        # 检测关键点
        keypoints = self.orb.detect(image, None)
        
        # 计算描述子
        keypoints, descriptors = self.orb.compute(image, keypoints)
        
        return keypoints, descriptors
    
    def visualize_features(self, image: np.ndarray, keypoints: List) -> np.ndarray:
        """
        可视化特征点
        
        Args:
            image: 输入图像
            keypoints: 特征点列表
            
        Returns:
            标注了特征点的图像
        """
        # 绘制特征点
        result = cv2.drawKeypoints(image, keypoints, None, 
                                 flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        return result


class FeatureMatcher:
    """特征匹配器 - 匹配不同帧之间的特征点"""
    
    def __init__(self, match_ratio: float = 0.75):
        """
        初始化特征匹配器
        
        Args:
            match_ratio: 匹配比例阈值（Lowe's ratio test）
        """
        self.match_ratio = match_ratio
        # 使用暴力匹配器（简单但有效）
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    
    def match_features(self, desc1: np.ndarray, desc2: np.ndarray) -> List[cv2.DMatch]:
        """
        匹配两帧之间的特征点
        
        Args:
            desc1: 第一帧的特征描述子
            desc2: 第二帧的特征描述子
            
        Returns:
            匹配的特征点对
        """
        # 进行特征匹配
        matches = self.matcher.knnMatch(desc1, desc2, k=2)
        
        # 应用Lowe's ratio test筛选好的匹配
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.match_ratio * n.distance:
                    good_matches.append(m)
        
        return good_matches
    
    def visualize_matches(self, img1: np.ndarray, img2: np.ndarray, 
                         kp1: List, kp2: List, matches: List[cv2.DMatch]) -> np.ndarray:
        """
        可视化特征匹配结果
        
        Args:
            img1: 第一帧图像
            img2: 第二帧图像
            kp1: 第一帧特征点
            kp2: 第二帧特征点
            matches: 匹配结果
            
        Returns:
            显示匹配结果的图像
        """
        # 绘制匹配结果
        result = cv2.drawMatches(img1, kp1, img2, kp2, matches, None,
                               flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        return result


class MotionEstimator:
    """运动估计器 - 估计相机运动"""
    
    def __init__(self, min_inliers: int = 10):
        """
        初始化运动估计器
        
        Args:
            min_inliers: 最小内点数量
        """
        self.min_inliers = min_inliers
    
    def estimate_motion(self, kp1: List, kp2: List, 
                       matches: List[cv2.DMatch], K: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[int]]:
        """
        估计相机运动
        
        Args:
            kp1: 第一帧特征点
            kp2: 第二帧特征点
            matches: 特征匹配
            K: 相机内参矩阵
            
        Returns:
            R: 旋转矩阵
            t: 平移向量
            inliers: 内点索引
        """
        if len(matches) < self.min_inliers:
            return None, None, []
        
        # 提取匹配点的坐标
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
        
        # 使用RANSAC估计本质矩阵
        E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, 
                                      prob=0.999, threshold=1.0)
        
        if E is None:
            return None, None, []
        
        # 从本质矩阵恢复相机运动
        _, R, t, mask = cv2.recoverPose(E, pts1, pts2, K, mask=mask)
        
        # 获取内点
        inliers = np.where(mask.ravel() == 1)[0]
        
        return R, t, inliers
    
    def calculate_scale(self, depth1: np.ndarray, depth2: np.ndarray, 
                       pts1: np.ndarray, pts2: np.ndarray, 
                       matches: List[cv2.DMatch]) -> float:
        """
        计算尺度因子（如果有深度信息）
        
        Args:
            depth1: 第一帧深度图
            depth2: 第二帧深度图
            pts1: 第一帧点坐标
            pts2: 第二帧点坐标
            matches: 特征匹配
            
        Returns:
            尺度因子
        """
        if depth1 is None or depth2 is None:
            return 1.0
        
        scales = []
        for match in matches:
            pt1 = pts1[match.queryIdx]
            pt2 = pts2[match.trainIdx]
            
            # 获取深度值
            d1 = depth1[int(pt1[1]), int(pt1[0])]
            d2 = depth2[int(pt2[1]), int(pt2[0])]
            
            if d1 > 0 and d2 > 0:
                # 计算尺度比例
                scale = d1 / d2
                if 0.1 < scale < 10.0:  # 合理的尺度范围
                    scales.append(scale)
        
        if len(scales) > 0:
            return np.median(scales)  # 使用中位数作为最终尺度
        else:
            return 1.0


class PoseTracker:
    """位姿跟踪器 - 维护相机位姿"""
    
    def __init__(self):
        """初始化位姿跟踪器"""
        # 相机位姿：初始位置在原点
        self.current_pose = np.eye(4)  # 4x4变换矩阵
        self.pose_history = [self.current_pose.copy()]  # 位姿历史
        
        # 运动统计
        self.total_distance = 0.0
        self.total_rotation = 0.0
    
    def update_pose(self, R: np.ndarray, t: np.ndarray, scale: float = 1.0):
        """
        更新相机位姿
        
        Args:
            R: 旋转矩阵
            t: 平移向量
            scale: 尺度因子
        """
        # 构建相对变换矩阵
        relative_transform = np.eye(4)
        relative_transform[:3, :3] = R
        relative_transform[:3, 3] = t * scale
        
        # 更新全局位姿
        self.current_pose = self.current_pose @ relative_transform
        
        # 记录位姿历史
        self.pose_history.append(self.current_pose.copy())
        
        # 更新统计信息
        self._update_statistics(R, t, scale)
    
    def _update_statistics(self, R: np.ndarray, t: np.ndarray, scale: float):
        """更新运动统计信息"""
        # 计算平移距离
        translation_distance = np.linalg.norm(t * scale)
        self.total_distance += translation_distance
        
        # 计算旋转角度（弧度转度）
        rotation_angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        self.total_rotation += np.degrees(rotation_angle)
    
    def get_current_position(self) -> np.ndarray:
        """获取当前位置"""
        return self.current_pose[:3, 3]
    
    def get_current_rotation(self) -> np.ndarray:
        """获取当前旋转"""
        return self.current_pose[:3, :3]
    
    def get_pose_history(self) -> List[np.ndarray]:
        """获取位姿历史"""
        return self.pose_history.copy()
    
    def get_statistics(self) -> Dict[str, float]:
        """获取运动统计信息"""
        return {
            'total_distance': self.total_distance,
            'total_rotation': self.total_rotation,
            'frame_count': len(self.pose_history)
        }


class SimpleSLAM:
    """简单SLAM系统 - 整合所有模块"""
    
    def __init__(self, camera_matrix: np.ndarray):
        """
        初始化SLAM系统
        
        Args:
            camera_matrix: 相机内参矩阵
        """
        self.K = camera_matrix
        
        # 初始化各个模块
        self.feature_extractor = FeatureExtractor()
        self.feature_matcher = FeatureMatcher()
        self.motion_estimator = MotionEstimator()
        self.pose_tracker = PoseTracker()
        
        # 存储关键帧信息
        self.keyframes = []
        self.current_keyframe = None
        
        # 地标点管理
        self.landmarks = []
        self.landmark_history = []
    
    def process_frame(self, image: np.ndarray, depth: Optional[np.ndarray] = None) -> Dict:
        """
        处理新的一帧
        
        Args:
            image: 输入图像
            depth: 深度图（可选）
            
        Returns:
            处理结果字典
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # 提取特征
        keypoints, descriptors = self.feature_extractor.extract_features(gray)
        
        # 如果是第一帧
        if self.current_keyframe is None:
            self.current_keyframe = {
                'image': gray,
                'keypoints': keypoints,
                'descriptors': descriptors,
                'pose': self.pose_tracker.current_pose.copy()
            }
            return {
                'status': 'first_frame',
                'keypoints': keypoints,
                'pose': self.pose_tracker.current_pose.copy()
            }
        
        # 特征匹配
        matches = self.feature_matcher.match_features(
            self.current_keyframe['descriptors'], descriptors
        )
        
        if len(matches) < 10:
            return {
                'status': 'insufficient_matches',
                'keypoints': keypoints,
                'matches': matches
            }
        
        # 运动估计
        R, t, inliers = self.motion_estimator.estimate_motion(
            self.current_keyframe['keypoints'], keypoints, matches, self.K
        )
        
        if R is None or t is None:
            return {
                'status': 'motion_estimation_failed',
                'keypoints': keypoints,
                'matches': matches
            }
        
        # 计算尺度（如果有深度信息）
        scale = 1.0
        if depth is not None:
            # 这里简化处理，实际应用中需要更复杂的尺度估计
            scale = self._estimate_scale_from_depth(depth, matches, keypoints)
        
        # 更新位姿
        self.pose_tracker.update_pose(R, t, scale)
        
        # 判断是否创建关键帧
        if self._should_create_keyframe():
            self._create_keyframe(gray, keypoints, descriptors)
        
        # 更新地标点
        self._update_landmarks(keypoints, matches, inliers)
        
        return {
            'status': 'success',
            'keypoints': keypoints,
            'matches': matches,
            'inliers': inliers,
            'motion': {'R': R, 't': t, 'scale': scale},
            'pose': self.pose_tracker.current_pose.copy(),
            'statistics': self.pose_tracker.get_statistics()
        }
    
    def _should_create_keyframe(self) -> bool:
        """判断是否应该创建关键帧"""
        if len(self.keyframes) == 0:
            return True
        
        # 简单的关键帧选择策略：距离和角度变化
        current_pose = self.pose_tracker.current_pose
        last_keyframe_pose = self.keyframes[-1]['pose']
        
        # 计算平移距离
        translation = current_pose[:3, 3] - last_keyframe_pose[:3, 3]
        distance = np.linalg.norm(translation)
        
        # 计算旋转角度
        relative_rotation = last_keyframe_pose[:3, :3].T @ current_pose[:3, :3]
        rotation_angle = np.arccos(np.clip((np.trace(relative_rotation) - 1) / 2, -1, 1))
        rotation_angle = np.degrees(rotation_angle)
        
        # 阈值设置
        distance_threshold = 0.5  # 米
        rotation_threshold = 30.0  # 度
        
        return distance > distance_threshold or rotation_angle > rotation_threshold
    
    def _create_keyframe(self, image: np.ndarray, keypoints: List, descriptors: np.ndarray):
        """创建新的关键帧"""
        keyframe = {
            'image': image.copy(),
            'keypoints': keypoints,
            'descriptors': descriptors,
            'pose': self.pose_tracker.current_pose.copy(),
            'timestamp': len(self.keyframes)
        }
        
        self.keyframes.append(keyframe)
        self.current_keyframe = keyframe
        
        print(f"创建关键帧 #{len(self.keyframes)}")
    
    def _update_landmarks(self, keypoints: List, matches: List, inliers: List):
        """更新地标点"""
        # 简化的地标点更新
        # 实际应用中需要更复杂的3D重建和跟踪
        pass
    
    def _estimate_scale_from_depth(self, depth: np.ndarray, matches: List, keypoints: List) -> float:
        """从深度信息估计尺度"""
        # 简化的尺度估计
        # 实际应用中需要更复杂的尺度估计算法
        return 1.0
    
    def get_system_status(self) -> Dict:
        """获取系统状态"""
        return {
            'pose_tracker': self.pose_tracker.get_statistics(),
            'keyframes': len(self.keyframes),
            'landmarks': len(self.landmarks),
            'current_pose': self.pose_tracker.current_pose.copy()
        }
    
    def reset(self):
        """重置系统"""
        self.pose_tracker = PoseTracker()
        self.keyframes = []
        self.current_keyframe = None
        self.landmarks = []
        self.landmark_history = []
        print("SLAM系统已重置")


def create_camera_matrix(fx: float = 1000.0, fy: float = 1000.0, 
                        cx: float = 320.0, cy: float = 240.0) -> np.ndarray:
    """
    创建相机内参矩阵
    
    Args:
        fx: x方向焦距
        fy: y方向焦距
        cx: 主点x坐标
        cy: 主点y坐标
        
    Returns:
        相机内参矩阵
    """
    return np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float32) 