#!/usr/bin/env python3
"""
Rokae机械臂客户端测试脚本 - 使用预录制数据集视频
用于排查视频信号处理差异问题
"""

import numpy as np
import cv2
import sys
from dataclasses import dataclass, field
from typing import List, Literal
import tyro

# 添加必要的路径
sys.path.insert(0, "/home/yaoyh-4090/workspace/Isaac-GR00T")
sys.path.insert(0, "/home/yaoyh-4090/workspace/lerobot/src")

from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.data.embodiment_tags import EMBODIMENT_TAG_MAPPING
from gr00t.eval.service import ExternalRobotInferenceClient
from gr00t.experiment.data_config import load_data_config
from lerobot.robots.rokae_sr3.config_rokae_sr3 import ROKAESR3Config
from lerobot.robots.rokae_sr3.rokae_sr3 import ROKAESR3


@dataclass
class ArgsConfig:
    """测试脚本配置参数"""
    
    host: str = "localhost"
    """推理服务主机地址"""
    
    port: int = 5555
    """推理服务端口"""
    
    dataset_path: str = "/home/yaoyh-4090/workspace/lerobot/demo_data/rokae_sr3"
    """预录制数据集路径"""
    
    data_config: str = "rokae_sr3"
    """数据配置名称"""
    
    embodiment_tag: Literal[tuple(EMBODIMENT_TAG_MAPPING.keys())] = "new_embodiment"
    """机器人类型标签"""
    
    video_backend: Literal["decord", "torchvision_av"] = "torchvision_av"
    """视频后端"""
    
    trajectory_id: int = 0
    """使用的轨迹ID"""
    
    base_index: int = 0
    """使用的基准索引"""
    
    modality_keys: List[str] = field(default_factory=lambda: ["single_arm", "gripper"])
    """模态键"""
    
    test_steps: int = 10
    """测试步数"""


class RokaeDatasetTestClient:
    def __init__(self, args: ArgsConfig):
        self.args = args
        
        # 连接到推理服务
        self.policy = ExternalRobotInferenceClient(host=args.host, port=args.port)
        
        # 创建ROKAESR3实例（仅用于获取关节状态，不用于控制）
        self.config = ROKAESR3Config()
        self.robot = ROKAESR3(self.config)
        
        # 连接机器人（仅用于获取当前状态）
        self.robot.connect()
        
        # 加载数据集
        self.dataset = self._load_dataset()
        
        # 相机键（根据配置自动获取）
        self.camera_keys = list(self.config.cameras.keys())
        
        print("Rokae机械臂数据集测试客户端初始化完成")
        print(f"数据集路径: {args.dataset_path}")
        print(f"轨迹ID: {args.trajectory_id}")
        print(f"相机键: {self.camera_keys}")

    def _load_dataset(self):
        """加载预录制数据集"""
        # 加载数据配置
        data_config = load_data_config(self.args.data_config)
        modality_config = data_config.modality_config()
        
        # 创建数据集
        dataset = LeRobotSingleDataset(
            dataset_path=self.args.dataset_path,
            modality_configs=modality_config,
            video_backend=self.args.video_backend,
            video_backend_kwargs=None,
            transforms=None,
            embodiment_tag=self.args.embodiment_tag,
        )
        
        print(f"数据集加载成功，包含 {len(dataset.trajectory_lengths)} 个轨迹")
        print(f"轨迹长度: {dataset.trajectory_lengths}")
        
        return dataset

    def get_observation_from_dataset(self, trajectory_id: int, base_index: int):
        """从数据集中获取观测数据（与eval_policy.py相同的方式）"""
        # 从数据集中获取原始观测数据
        raw_obs = self.dataset.get_step_data(trajectory_id, base_index)
        
        # 处理观测数据格式以匹配推理服务期望的格式
        processed_obs = {}
        
        # 处理状态数据
        if "state.single_arm" in raw_obs:
            # 确保形状正确 [1, 6]
            state_data = raw_obs["state.single_arm"]
            if state_data.ndim == 1:
                state_data = state_data[np.newaxis, :]  # [1, 6]
            elif state_data.ndim == 2 and state_data.shape[0] > 1:
                state_data = state_data[:1, :]  # 取第一帧 [1, 6]
            processed_obs["state.single_arm"] = state_data.astype(np.float32)
        
        if "state.gripper" in raw_obs:
            # 确保形状正确 [1, 1]
            gripper_data = raw_obs["state.gripper"]
            if gripper_data.ndim == 1:
                gripper_data = gripper_data[np.newaxis, np.newaxis]  # [1, 1]
            elif gripper_data.ndim == 2 and gripper_data.shape[1] > 1:
                gripper_data = gripper_data[:1, :1]  # 取第一帧 [1, 1]
            processed_obs["state.gripper"] = gripper_data.astype(np.float32)
        
        # 处理视频数据
        for key in raw_obs:
            if key.startswith("video."):
                # 确保视频数据形状正确 [1, H, W, 3]
                video_data = raw_obs[key]
                if video_data.ndim == 3:  # [H, W, 3]
                    video_data = video_data[np.newaxis, ...]  # [1, H, W, 3]
                elif video_data.ndim == 4 and video_data.shape[0] > 1:
                    video_data = video_data[:1, ...]  # 取第一帧 [1, H, W, 3]
                
                # 确保数据类型正确
                if video_data.dtype != np.uint8:
                    video_data = (video_data * 255).astype(np.uint8)
                
                processed_obs[key] = video_data
        
        # 添加语言指令
        processed_obs["annotation.human.task_description"] = ["grasp bottle"]
        
        # 打印调试信息
        print("从数据集获取的观测数据格式:")
        for key, value in processed_obs.items():
            if isinstance(value, np.ndarray):
                print(f"{key}: shape={value.shape}, dtype={value.dtype}")
            else:
                print(f"{key}: type={type(value)}")
        
        return processed_obs

    def get_observation_from_robot(self):
        """从真实机器人获取观测数据（与原始inference_client.py相同的方式）"""
        # 获取ROKAESR3的观测数据
        obs_dict = self.robot.get_observation()
        
        # 转换观测数据格式以匹配VLA模型期望的格式
        processed_obs = {}
        
        # 处理关节状态
        joint_positions = []
        gripper_state = 0.0
        
        # 提取关节位置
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
        
        # 转换为VLA模型期望的格式
        processed_obs["state.single_arm"] = np.array([joint_positions], dtype=np.float32)  # [1, 6]
        processed_obs["state.gripper"] = np.array([[gripper_state]], dtype=np.float32)    # [1, 1]
        
        # 处理相机图像
        for cam_key in self.camera_keys:
            if cam_key in obs_dict and obs_dict[cam_key] is not None:
                image = obs_dict[cam_key]
                if len(image.shape) == 3:
                    video_key = f"video.{cam_key}"
                    if image.shape[-1] == 3:  # HWC格式
                        if image.shape[0] == 480 and image.shape[1] == 640:
                            processed_obs[video_key] = image[np.newaxis, ...]  # [1, 480, 640, 3]
                        else:
                            resized_image = cv2.resize(image, (640, 480))
                            processed_obs[video_key] = resized_image[np.newaxis, ...]  # [1, 480, 640, 3]
                    else:  # CHW格式
                        if image.shape[0] == 3:
                            image_hwc = np.transpose(image, (1, 2, 0))
                            resized_image = cv2.resize(image_hwc, (640, 480))
                            processed_obs[video_key] = resized_image[np.newaxis, ...]  # [1, 480, 640, 3]
                else:
                    video_key = f"video.{cam_key}"
                    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    resized_image = cv2.resize(rgb_image, (640, 480))
                    processed_obs[video_key] = resized_image[np.newaxis, ...]  # [1, 480, 640, 3]
            else:
                video_key = f"video.{cam_key}"
                processed_obs[video_key] = np.zeros((1, 480, 640, 3), dtype=np.uint8)
        
        # 添加语言指令
        processed_obs["annotation.human.task_description"] = ["grasp bottle"]
        
        print("从机器人获取的观测数据格式:")
        for key, value in processed_obs.items():
            if isinstance(value, np.ndarray):
                print(f"{key}: shape={value.shape}, dtype={value.dtype}")
            else:
                print(f"{key}: type={type(value)}")
        
        return processed_obs

    def compare_observations(self, dataset_obs, robot_obs):
        """比较两种观测数据的差异"""
        print("\n=== 观测数据比较 ===")
        
        # 比较键的差异
        dataset_keys = set(dataset_obs.keys())
        robot_keys = set(robot_obs.keys())
        
        print(f"数据集观测键: {dataset_keys}")
        print(f"机器人观测键: {robot_keys}")
        print(f"共同键: {dataset_keys & robot_keys}")
        print(f"数据集特有键: {dataset_keys - robot_keys}")
        print(f"机器人特有键: {robot_keys - dataset_keys}")
        
        # 比较共同键的数据差异
        common_keys = dataset_keys & robot_keys
        for key in common_keys:
            dataset_val = dataset_obs[key]
            robot_val = robot_obs[key]
            
            print(f"\n--- {key} ---")
            
            # 处理不同类型的数据
            if isinstance(dataset_val, np.ndarray) and isinstance(robot_val, np.ndarray):
                # 处理numpy数组
                print(f"数据集形状: {dataset_val.shape}, 机器人形状: {robot_val.shape}")
                print(f"数据集类型: {dataset_val.dtype}, 机器人类型: {robot_val.dtype}")
                
                if dataset_val.shape == robot_val.shape:
                    # 计算差异
                    diff = np.abs(dataset_val.astype(np.float32) - robot_val.astype(np.float32))
                    max_diff = np.max(diff)
                    mean_diff = np.mean(diff)
                    print(f"最大差异: {max_diff:.6f}, 平均差异: {mean_diff:.6f}")
                    
                    # 检查数据范围
                    print(f"数据集范围: [{dataset_val.min():.4f}, {dataset_val.max():.4f}]")
                    print(f"机器人范围: [{robot_val.min():.4f}, {robot_val.max():.4f}]")
                else:
                    print("形状不匹配，无法直接比较")
                    
            elif isinstance(dataset_val, list) and isinstance(robot_val, list):
                # 处理列表
                print(f"数据集值: {dataset_val}")
                print(f"机器人值: {robot_val}")
                print(f"数据集长度: {len(dataset_val)}, 机器人长度: {len(robot_val)}")
                
                # 比较列表内容
                if len(dataset_val) == len(robot_val):
                    for i, (d_val, r_val) in enumerate(zip(dataset_val, robot_val)):
                        if d_val == r_val:
                            print(f"  索引 {i}: 相同 - '{d_val}'")
                        else:
                            print(f"  索引 {i}: 不同 - 数据集: '{d_val}', 机器人: '{r_val}'")
                else:
                    print("列表长度不同，无法逐项比较")
                    
            else:
                # 处理其他类型
                print(f"数据集类型: {type(dataset_val)}, 值: {dataset_val}")
                print(f"机器人类型: {type(robot_val)}, 值: {robot_val}")
                print(f"类型是否相同: {type(dataset_val) == type(robot_val)}")
                print(f"值是否相同: {dataset_val == robot_val}")

    def test_inference_with_dataset_video(self):
        """使用数据集视频进行推理测试"""
        print("\n=== 使用数据集视频进行推理测试 ===")
        
        # 从数据集中获取观测数据
        dataset_obs = self.get_observation_from_dataset(
            self.args.trajectory_id, self.args.base_index
        )
        
        # 获取推理结果
        print("发送观测数据到推理服务...")
        action = self.policy.get_action(dataset_obs)
        
        # 分析推理结果
        print("\n推理结果:")
        for key, value in action.items():
            if isinstance(value, np.ndarray):
                print(f"{key}: shape={value.shape}, dtype={value.dtype}")
                if value.size > 0:
                    print(f"  数据范围: [{value.min():.4f}, {value.max():.4f}]")
            else:
                print(f"{key}: type={type(value)}")
        
        return action

    def test_inference_with_robot_video(self):
        """使用机器人视频进行推理测试"""
        print("\n=== 使用机器人视频进行推理测试 ===")
        
        # 从机器人获取观测数据
        robot_obs = self.get_observation_from_robot()
        
        # 获取推理结果
        print("发送观测数据到推理服务...")
        action = self.policy.get_action(robot_obs)
        
        # 分析推理结果
        print("\n推理结果:")
        for key, value in action.items():
            if isinstance(value, np.ndarray):
                print(f"{key}: shape={value.shape}, dtype={value.dtype}")
                if value.size > 0:
                    print(f"  数据范围: [{value.min():.4f}, {value.max():.4f}]")
            else:
                print(f"{key}: type={type(value)}")
        
        return action

    def run_comparison_test(self):
        """运行比较测试"""
        try:
            print("开始比较测试...")
            
            # 测试1: 使用数据集视频
            dataset_action = self.test_inference_with_dataset_video()
            
            # 测试2: 使用机器人视频
            robot_action = self.test_inference_with_robot_video()
            
            # 比较观测数据
            dataset_obs = self.get_observation_from_dataset(
                self.args.trajectory_id, self.args.base_index
            )
            robot_obs = self.get_observation_from_robot()
            self.compare_observations(dataset_obs, robot_obs)
            
            # 比较动作结果
            print("\n=== 动作结果比较 ===")
            for key in dataset_action:
                if key in robot_action:
                    dataset_val = dataset_action[key]
                    robot_val = robot_action[key]
                    
                    print(f"\n--- {key} ---")
                    
                    if isinstance(dataset_val, np.ndarray) and isinstance(robot_val, np.ndarray):
                        print(f"数据集动作形状: {dataset_val.shape}")
                        print(f"机器人动作形状: {robot_val.shape}")
                        
                        if dataset_val.shape == robot_val.shape:
                            diff = np.abs(dataset_val - robot_val)
                            print(f"动作差异 - 最大: {np.max(diff):.6f}, 平均: {np.mean(diff):.6f}")
                            
                            # 检查动作范围
                            print(f"数据集动作范围: [{dataset_val.min():.4f}, {dataset_val.max():.4f}]")
                            print(f"机器人动作范围: [{robot_val.min():.4f}, {robot_val.max():.4f}]")
                            
                            # 检查第一个动作步骤的差异（最重要的比较）
                            if dataset_val.ndim >= 1 and robot_val.ndim >= 1:
                                first_step_diff = np.abs(dataset_val[0] - robot_val[0])
                                print(f"第一步动作差异: {first_step_diff}")
                                print(f"第一步动作差异 - 最大: {np.max(first_step_diff):.6f}, 平均: {np.mean(first_step_diff):.6f}")
                        else:
                            print("动作形状不匹配")
                    else:
                        print(f"数据集动作类型: {type(dataset_val)}")
                        print(f"机器人动作类型: {type(robot_val)}")
            
            print("\n测试完成！")
            
        except Exception as e:
            print(f"测试过程中出错: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # 断开机器人连接
            self.robot.disconnect()


def main():
    # 解析参数
    args = tyro.cli(ArgsConfig)
    
    # 创建测试客户端
    client = RokaeDatasetTestClient(args)
    
    # 运行比较测试
    client.run_comparison_test()


if __name__ == "__main__":
    main()