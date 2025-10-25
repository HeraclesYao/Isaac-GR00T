#!/usr/bin/env python3
"""
Rokae机械臂客户端示例
"""

import numpy as np
import cv2
from gr00t.eval.service import ExternalRobotInferenceClient
import sys
sys.path.insert(0, "/home/yaoyh-4090/workspace/lerobot/src")
from lerobot.robots.rokae_sr3.config_rokae_sr3 import ROKAESR3Config
from lerobot.robots.rokae_sr3.rokae_sr3 import ROKAESR3

class RokaeRobotClient:
    def __init__(self, host="localhost", port=5555):
        # 连接到推理服务
        self.policy = ExternalRobotInferenceClient(host=host, port=port)
        
        # 创建ROKAESR3实例
        self.config = ROKAESR3Config()
        self.robot = ROKAESR3(self.config)
        
        # 连接机器人
        self.robot.connect()
        
        # 相机键（根据配置自动获取）
        self.camera_keys = list(self.config.cameras.keys())

    def get_observation(self):
        """使用ROKAESR3获取Rokae机械臂的观测数据"""
        # 获取ROKAESR3的观测数据
        obs_dict = self.robot.get_observation()
        
        # 转换观测数据格式以匹配VLA模型期望的格式
        processed_obs = {}
        
        # 处理关节状态
        joint_positions = []
        gripper_state = 0.0
        
        # 提取关节位置（根据配置的关节名称）
        arm_joint_names = self.config.ros2_interface.arm_joint_names
        gripper_joint_name = self.config.ros2_interface.gripper_joint_name
        
        for joint_name in arm_joint_names:
            joint_key = f"{joint_name}.pos"
            if joint_key in obs_dict:
                joint_positions.append(obs_dict[joint_key])
        
        # 提取夹爪状态
        if gripper_joint_name:
            gripper_key = f"{gripper_joint_name}.pos"
            if gripper_key in obs_dict:
                gripper_state = obs_dict[gripper_key]
        
        # 转换为VLA模型期望的格式 - 修正数据形状
        # 模型期望的格式可能是 [batch_size, sequence_length, num_joints]
        # 或者 [batch_size, num_joints]
        processed_obs["state.single_arm"] = np.array([joint_positions], dtype=np.float64)  # [1, 6]
        processed_obs["state.gripper"] = np.array([[gripper_state]], dtype=np.float64)    # [1, 1]
        
        # 处理相机图像 - 修正键名格式
        for cam_key in self.camera_keys:
            if cam_key in obs_dict and obs_dict[cam_key] is not None:
                # 确保图像格式正确
                image = obs_dict[cam_key]
                if len(image.shape) == 3:
                    # 如果是RGB图像，直接使用
                    video_key = f"video.{cam_key}"
                    # 确保图像格式正确并添加批次维度
                    if image.shape[-1] == 3:  # HWC格式
                        processed_obs[video_key] = image[np.newaxis, ...]  # [1, H, W, 3]
                    else:  # CHW格式
                        processed_obs[video_key] = image[np.newaxis, ...]  # [1, C, H, W]
                else:
                    # 如果是其他格式，转换为RGB
                    video_key = f"video.{cam_key}"
                    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    processed_obs[video_key] = rgb_image[np.newaxis, ...]  # [1, H, W, 3]
            else:
                # 返回黑色图像作为占位符
                video_key = f"video.{cam_key}"
                processed_obs[video_key] = np.zeros((1, 480, 640, 3), dtype=np.uint8)
        
        # 添加语言指令
        processed_obs["annotation.human.task_description"] = ["grasp bottle"]
        
        # 打印调试信息
        print("观测数据格式:")
        for key, value in processed_obs.items():
            if isinstance(value, np.ndarray):
                print(f"{key}: shape={value.shape}, dtype={value.dtype}")
            else:
                print(f"{key}: type={type(value)}")
        
        return processed_obs

    def execute_action(self, action_chunk):
        """使用ROKAESR3执行动作 - 基于mercury_robot_tool_gui的控制方式"""
        try:
            # 首先打印接收到的action_chunk内容
            print("=== 接收到的action_chunk内容 ===")
            for key, value in action_chunk.items():
                if isinstance(value, np.ndarray):
                    print(f"{key}: shape={value.shape}, dtype={value.dtype}")
                    # 检查数组是否为空，避免统计操作错误
                    if value.size > 0:
                        print(f"  数据范围: min={value.min():.4f}, max={value.max():.4f}")
                    else:
                        print(f"  数据范围: 空数组，无数据范围")
                else:
                    print(f"{key}: type={type(value)}, value={value}")
            print("================================")
            
            # 从动作块中提取第一个动作
            arm_action = action_chunk["action.single_arm"][0]  # 期望形状 [6] 或 [1, 6]
            
            # 检查夹爪动作是否存在且维度不为0 - 修复形状检查逻辑
            if "action.gripper" in action_chunk and action_chunk["action.gripper"].size > 0:
                # 正确处理一维数组 (16,) 的情况
                if action_chunk["action.gripper"].ndim == 1:
                    gripper_action = action_chunk["action.gripper"][0]  # 从一维数组中提取第一个元素
                elif action_chunk["action.gripper"].ndim == 2:
                    gripper_action = action_chunk["action.gripper"][0]  # 从二维数组中提取第一行
                else:
                    print("夹爪状态：", action_chunk["action.gripper"])
                    print("警告: 夹爪动作维度异常，使用默认夹爪状态")
                    gripper_action = np.array([0.0])  # 默认夹爪状态
            else:
                print("夹爪状态：", action_chunk["action.gripper"])
                # 如果夹爪动作维度为0，使用默认值或保持当前状态
                print("警告: 夹爪动作维度为0，使用默认夹爪状态")
                gripper_action = np.array([0.0])  # 默认夹爪状态
            
            # 确保动作数据格式正确
            if isinstance(arm_action, np.ndarray):
                if arm_action.ndim == 2:  # [1, 6]
                    arm_action = arm_action[0]  # 转换为 [6]
                elif arm_action.ndim == 1:  # [6]
                    pass  # 保持原样
                else:
                    raise ValueError(f"意外的arm_action形状: {arm_action.shape}")
            
            if isinstance(gripper_action, np.ndarray):
                if gripper_action.ndim == 2:  # [1, 1]
                    gripper_action = gripper_action[0, 0]  # 转换为标量
                elif gripper_action.ndim == 1:  # [1]
                    gripper_action = gripper_action[0]  # 转换为标量
                else:
                    raise ValueError(f"意外的gripper_action形状: {gripper_action.shape}")
            
            # 使用mercury_robot_tool_gui的控制方式
            # 构建关节位置控制消息
            joint_positions = []
            for i in range(len(arm_action)):
                joint_positions.append(float(arm_action[i]))
            
            # # 构建控制消息（模仿mercury_robot_tool_gui的格式）
            # control_msg = {
            #     "Cmd": 2,  # 关节位置控制命令
            #     "jointPosition": joint_positions,
            #     "speed": [0.15],  # 速度参数
            #     "acc": [0.0]      # 加速度参数
            # }
            
            # # 打印要发送的控制消息
            # print(f"发送给机器人的控制消息: {control_msg}")
            
            # 使用ROKAESR3的send_action方法发送控制消息
            # 这里需要将控制消息转换为ROKAESR3期望的格式
            action_dict = {}
            
            # 添加臂关节动作
            arm_joint_names = self.config.ros2_interface.arm_joint_names
            for i, joint_name in enumerate(arm_joint_names):
                if i < len(arm_action):
                    action_dict[f"{joint_name}.pos"] = float(arm_action[i])
            
            # 添加夹爪动作（如果配置了夹爪）
            if self.config.ros2_interface.gripper_joint_name:
                action_dict["gripper.pos"] = float(gripper_action)
            
            # 发送动作
            self.robot.send_action(action_dict)
            
        except Exception as e:
            print(f"执行动作时出错: {e}")
            print(f"action_chunk keys: {action_chunk.keys()}")
            for key, value in action_chunk.items():
                if isinstance(value, np.ndarray):
                    print(f"{key}: shape={value.shape}, dtype={value.dtype}")
                else:
                    print(f"{key}: type={type(value)}")

    def run(self):
        """主循环"""
        try:
            while True:
                # 获取观测
                obs = self.get_observation()
                
                # 获取动作
                action = self.policy.get_action(obs)
                
                # 执行动作
                self.execute_action(action)
                
        except KeyboardInterrupt:
            print("程序终止")
        except Exception as e:
            print(f"运行过程中出错: {e}")
        finally:
            # 断开连接
            self.robot.disconnect()

if __name__ == "__main__":
    client = RokaeRobotClient(host="localhost", port=5555)
    client.run()