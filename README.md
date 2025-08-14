# Simple SLAM 系统

一个简单易懂的SLAM（同时定位与建图）系统，帮助初学者理解SLAM的基本原理。

## 什么是SLAM？

SLAM = Simultaneous Localization and Mapping（同时定位与建图）

想象你在一个完全陌生的房间里，蒙着眼睛走路。你需要：
1. **知道自己在哪里**（定位）
2. **记住房间的布局**（建图）
3. **这两个任务要同时进行**

## 项目特点

- 🚀 **简单易懂**：代码结构清晰，注释详细
- 📚 **教育友好**：每个模块都有详细说明
- 🎯 **功能完整**：包含SLAM的核心功能
- 📊 **可视化**：实时显示轨迹和地图
- 🔧 **易于扩展**：模块化设计，便于添加新功能

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 运行基础演示
```bash
python examples/basic_demo.py
```

### 3. 运行交互式演示
```bash
python examples/interactive_demo.py
```

## 项目结构

```
simple_slam/
├── simple_slam.py           # 主程序入口
├── slam_core.py             # SLAM核心算法
├── visualization.py          # 可视化模块
├── data/                    # 数据目录
├── output/                  # 输出结果
└── examples/                # 示例脚本
```

## SLAM核心概念

### 1. 前端（Frontend）
- **特征提取**：从图像中提取关键点
- **特征匹配**：匹配不同帧之间的特征点
- **运动估计**：计算相机移动的距离和角度

### 2. 后端（Backend）
- **位姿图优化**：优化所有帧的位置和姿态
- **回环检测**：发现"我来过这里"
- **全局优化**：修正累积误差

### 3. 地图管理（Mapping）
- **地标点管理**：维护3D特征点
- **关键帧选择**：选择重要的帧保存
- **地图更新**：实时更新环境地图

## 学习路径

1. **理解基础概念**：阅读README和代码注释
2. **运行示例**：运行基础演示，观察结果
3. **修改参数**：调整参数，观察影响
4. **添加功能**：尝试添加新的SLAM功能
5. **深入理解**：研究更复杂的SLAM算法

## 技术栈

- **Python 3.7+**：主要编程语言
- **OpenCV**：图像处理和特征提取
- **NumPy**：数值计算
- **Matplotlib**：数据可视化
- **Scikit-learn**：机器学习算法

## 贡献

欢迎提交Issue和Pull Request！

## 许可证

MIT License 