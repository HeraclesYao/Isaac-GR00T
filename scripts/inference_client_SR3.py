#!/usr/bin/env python3
"""
Rokae机械臂客户端示例 - 修复版本
"""

import numpy as np
import cv2
from gr00t.eval.service import ExternalRobotInferenceClient
import sys
sys.path.insert(0, "/home/yaoyh-4090/workspace/lerobot/src")
from lerobot.robots.rokae_sr3.config_rokae_sr3 import ROKAESR3Config
from lerobot.robots.rokae_sr3.rokae_sr3 import ROKAESR3

class RokaeRobotClient:
    def __init__(self, host="localhost", port=5555, data_config_name="rokae_sr3"):
        # 连接到推理服务
        self.policy = ExternalRobotInferenceClient(host=host, port=port)
        
        # 创建ROKAESR3实例
        self.config = ROKAESR3Config()
        self.robot = ROKAESR3(self.config)
        
        # 连接机器人
        self.robot.connect()
        
        # 相机键（根据配置自动获取）
        self.camera_keys = list(self.config.cameras.keys())
        
        # 打印调试信息
        print("Rokae机械臂客户端初始化完成")
        print(f"相机键: {self.camera_keys}")

    def get_observation(self):
        """使用ROKAESR3获取Rokae机械臂的观测数据 - 修复版本"""
        # 获取ROKAESR3的观测数据
        obs_dict = self.robot.get_observation()
        
        # 转换观测数据格式以匹配VLA模型期望的格式
        processed_obs = {}
        
        # 处理关节状态 - 确保与训练数据格式一致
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
        
        # 转换为VLA模型期望的格式 - 修复形状问题
        # 根据数据配置，确保形状与训练时一致
        processed_obs["state.single_arm"] = np.array([joint_positions], dtype=np.float32)  # [1, 6]
        processed_obs["state.gripper"] = np.array([[gripper_state]], dtype=np.float32)    # [1, 1]
        
        # 处理相机图像 - 关键修复：使用原始分辨率640x480
        for cam_key in self.camera_keys:
            if cam_key in obs_dict and obs_dict[cam_key] is not None:
                # 确保图像格式正确
                image = obs_dict[cam_key]
                if len(image.shape) == 3:
                    # 如果是RGB图像，直接使用
                    video_key = f"video.{cam_key}"
                    # 关键修复：使用原始分辨率640x480，不要调整大小
                    if image.shape[-1] == 3:  # HWC格式
                        # 检查图像尺寸，如果是640x480就保持原样
                        if image.shape[0] == 480 and image.shape[1] == 640:
                            processed_obs[video_key] = image[np.newaxis, ...]  # [1, 480, 640, 3]
                        else:
                            # 如果不是640x480，调整到正确尺寸
                            resized_image = cv2.resize(image, (640, 480))
                            processed_obs[video_key] = resized_image[np.newaxis, ...]  # [1, 480, 640, 3]
                    else:  # CHW格式
                        # 转换为HWC格式
                        if image.shape[0] == 3:  # C,H,W -> H,W,C
                            image_hwc = np.transpose(image, (1, 2, 0))
                            # 调整到640x480
                            resized_image = cv2.resize(image_hwc, (640, 480))
                            processed_obs[video_key] = resized_image[np.newaxis, ...]  # [1, 480, 640, 3]
                else:
                    # 如果是其他格式，转换为RGB
                    video_key = f"video.{cam_key}"
                    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    # 调整到640x480
                    resized_image = cv2.resize(rgb_image, (640, 480))
                    processed_obs[video_key] = resized_image[np.newaxis, ...]  # [1, 480, 640, 3]
            else:
                # 返回黑色图像作为占位符，使用正确的分辨率640x480
                video_key = f"video.{cam_key}"
                processed_obs[video_key] = np.zeros((1, 480, 640, 3), dtype=np.uint8)
        
        # 添加语言指令 - 使用与训练时一致的格式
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
        """使用ROKAESR3执行动作 - 修复版本"""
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
            
            # 关节动作的实际范围（根据您提供的训练数据）
            arm_action_min = np.array([-175, -155, -175, -175, -175, -175])
            arm_action_max = np.array([ 175,  140,  135,  175,  175,  175])
            gripper_min = 0.0
            gripper_max = 1.0
            
            # 关键修复：正确处理16步动作序列
            # 模型返回的是16步的动作序列，我们需要使用第一步
            if "action.single_arm" in action_chunk:
                arm_action_sequence = action_chunk["action.single_arm"]  # 形状应该是 [16, 6]
                if arm_action_sequence.ndim == 2 and arm_action_sequence.shape[0] == 16:
                    # 使用第一步动作
                    arm_action_normalized = arm_action_sequence[0]  # [6]
                elif arm_action_sequence.ndim == 3 and arm_action_sequence.shape[0] == 1:
                    # 如果形状是 [1, 16, 6]，使用第一步的第一个动作
                    arm_action_normalized = arm_action_sequence[0, 0]  # [6]
                else:
                    print(f"警告: 意外的arm_action形状: {arm_action_sequence.shape}")
                    # 尝试使用第一个元素
                    arm_action_normalized = arm_action_sequence[0] if arm_action_sequence.ndim > 0 else np.zeros(6)
            else:
                print("错误: 未找到action.single_arm")
                return
            
            # 处理夹爪动作
            gripper_action_normalized = 0.0
            if "action.gripper" in action_chunk and action_chunk["action.gripper"].size > 0:
                gripper_sequence = action_chunk["action.gripper"]
                if gripper_sequence.ndim == 2 and gripper_sequence.shape[0] == 16:
                    # 使用第一步动作
                    gripper_action_normalized = gripper_sequence[0, 0] if gripper_sequence.shape[1] > 0 else 0.0
                elif gripper_sequence.ndim == 1 and gripper_sequence.shape[0] == 16:
                    # 使用第一步动作
                    gripper_action_normalized = gripper_sequence[0]
                else:
                    print(f"警告: 意外的gripper_action形状: {gripper_sequence.shape}")
                    gripper_action_normalized = 0.0
            
            # # 关键修复：反归一化动作值
            # # 假设模型输出的动作范围是[-1, 1]，需要映射到实际关节范围
            # # 对于[-1, 1]范围到[min, max]的映射公式：actual = (normalized + 1) / 2 * (max - min) + min
            # arm_action_actual = (arm_action_normalized + 1) / 2 * (arm_action_max - arm_action_min) + arm_action_min
            # gripper_action_actual = gripper_action_normalized * (gripper_max - gripper_min) + gripper_min
            
            arm_action_actual = arm_action_normalized
            gripper_action_actual = gripper_action_normalized
            # 确保动作数据在合理范围内
            arm_action_actual = np.clip(arm_action_actual, arm_action_min, arm_action_max)
            gripper_action_actual = np.clip(gripper_action_actual, gripper_min, gripper_max)
            
            print(f"归一化动作 - 臂关节: {arm_action_normalized}, 夹爪: {gripper_action_normalized}")
            print(f"实际动作 - 臂关节: {arm_action_actual}, 夹爪: {gripper_action_actual}")
            
            # 使用ROKAESR3的send_action方法发送控制消息
            action_dict = {}
            
            # 添加臂关节动作
            arm_joint_names = self.config.ros2_interface.arm_joint_names
            for i, joint_name in enumerate(arm_joint_names):
                if i < len(arm_action_actual):
                    # 使用反归一化后的实际关节角度值
                    joint_value = float(arm_action_actual[i])
                    action_dict[f"{joint_name}.pos"] = joint_value
                    print(f"关节 {joint_name}: {joint_value:.4f} 度")
            
            # 添加夹爪动作（如果配置了夹爪）
            if self.config.ros2_interface.gripper_joint_name:
                action_dict["gripper.pos"] = float(gripper_action_actual)
                print(f"夹爪: {gripper_action_actual:.4f}")
            
            # 发送动作
            self.robot.send_action(action_dict)
            
            # 添加小延迟，避免动作过快
            import time
            time.sleep(0.1)  # 100ms延迟
            
        except Exception as e:
            print(f"执行动作时出错: {e}")
            import traceback
            traceback.print_exc()

    def run(self):
        """主循环"""
        try:
            step_count = 0
            while True:
                step_count += 1
                print(f"\n=== 步骤 {step_count} ===")
                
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
            import traceback
            traceback.print_exc()
        finally:
            # 断开连接
            self.robot.disconnect()

if __name__ == "__main__":
    client = RokaeRobotClient(host="localhost", port=5555, data_config_name="rokae_sr3")
    client.run()