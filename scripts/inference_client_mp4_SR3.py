#!/usr/bin/env python3
"""
Rokae机械臂客户端示例 - 从MP4文件获取视频数据版本
"""

import numpy as np
import cv2
import os
import glob
from gr00t.eval.service import ExternalRobotInferenceClient
# import sys
# sys.path.insert(0, "/home/yaoyh-4090/workspace/lerobot/src")
# from lerobot.robots.rokae_sr3.config_rokae_sr3 import ROKAESR3Config
# from lerobot.robots.rokae_sr3.rokae_sr3 import ROKAESR3

import sys
import importlib.util

# 更可靠的导入方法：修改sys.path并确保使用源码版本
def setup_import_paths():
    """设置导入路径，确保使用源码版本而不是已安装的包"""
    # 添加源码路径到sys.path的最前面
    lerobot_src_path = "/home/yaoyh-4090/workspace/lerobot/src"
    if lerobot_src_path not in sys.path:
        sys.path.insert(0, lerobot_src_path)
    
    # 强制重新加载相关的模块，确保使用源码版本
    modules_to_reload = [
        'lerobot', 'lerobot.robots', 'lerobot.robots.rokae_sr3',
        'lerobot.robots.rokae_sr3.config_rokae_sr3', 'lerobot.robots.rokae_sr3.rokae_sr3'
    ]
    
    for module_name in modules_to_reload:
        if module_name in sys.modules:
            del sys.modules[module_name]

# 设置导入路径
setup_import_paths()

# 现在导入模块 - 应该使用源码版本
from lerobot.robots.rokae_sr3.config_rokae_sr3 import ROKAESR3Config
from lerobot.robots.rokae_sr3.rokae_sr3 import ROKAESR3

class RokaeRobotClient:
    def __init__(self, host="localhost", port=5555, data_config_name="rokae_sr3", 
                 video_source="mp4", mp4_base_path="/home/yaoyh-4090/workspace/lerobot/demo_data/rokae_sr3/videos/chunk-000"):
        # 连接到推理服务
        self.policy = ExternalRobotInferenceClient(host=host, port=port)
        
        # 创建ROKAESR3实例
        self.config = ROKAESR3Config()
        self.robot = ROKAESR3(self.config)
        
        # 连接机器人
        self.robot.connect()
        
        # 相机键（根据配置自动获取）
        self.camera_keys = list(self.config.cameras.keys())
        
        # 视频源设置
        self.video_source = video_source  # "real" 或 "mp4"
        self.mp4_base_path = mp4_base_path
        
        # MP4视频读取器
        self.mp4_readers = {}
        self.current_frame_indices = {}
        
        # 初始化MP4读取器（如果使用MP4源）
        # if self.video_source == "mp4":
        #     self._init_mp4_readers()
        self._init_mp4_readers()

        self.show_video = True
        
        # 打印调试信息
        print("Rokae机械臂客户端初始化完成")
        print(f"相机键: {self.camera_keys}")
        print(f"视频源: {self.video_source}")
        if self.video_source == "mp4":
            print(f"MP4基础路径: {self.mp4_base_path}")

    def _init_mp4_readers(self):
        """初始化MP4视频读取器"""
        print("初始化MP4视频读取器...")
        
        # 为每个相机键查找对应的MP4文件
        for cam_key in self.camera_keys:
            # 构建MP4文件路径模式
            mp4_pattern = os.path.join(self.mp4_base_path, f"observation.images.{cam_key}", "*.mp4")
            mp4_files = glob.glob(mp4_pattern)
            
            if mp4_files:
                # 使用第一个找到的MP4文件
                mp4_file = mp4_files[0]
                print(f"为相机 {cam_key} 找到MP4文件: {mp4_file}")
                
                # 创建视频捕获对象
                cap = cv2.VideoCapture(mp4_file)
                if cap.isOpened():
                    self.mp4_readers[cam_key] = cap
                    self.current_frame_indices[cam_key] = 0
                else:
                    print(f"警告: 无法打开MP4文件: {mp4_file}")
            else:
                print(f"警告: 未找到相机 {cam_key} 的MP4文件，模式: {mp4_pattern}")
        
        # 如果没有找到任何MP4文件，使用默认的黑色图像
        if not self.mp4_readers:
            print("警告: 未找到任何MP4文件，将使用黑色图像作为视频源")

    def _get_mp4_frame(self, cam_key):
        """从MP4文件获取一帧图像"""
        if cam_key in self.mp4_readers:
            cap = self.mp4_readers[cam_key]
            ret, frame = cap.read()
            if ret:
                self.current_frame_indices[cam_key] += 1
                return frame
            else:
                # 如果视频结束，重置到开头
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if ret:
                    self.current_frame_indices[cam_key] = 1
                    return frame
                else:
                    print(f"警告: 无法从MP4文件读取帧，相机: {cam_key}")
        
        # 返回黑色图像作为后备
        return np.zeros((480, 640, 3), dtype=np.uint8)

    def _display_video_frame(self, image, cam_key, source_type):
        """显示视频帧用于调试"""
        if self.show_video:
            # 创建显示窗口
            window_name = f"Camera {cam_key} - {source_type}"
            
            # # 确保图像是BGR格式用于显示
            # if len(image.shape) == 3 and image.shape[2] == 3:
            #     # 检查是否是RGB格式，如果是则转换为BGR
            #     if image.dtype == np.uint8:
            #         # 简单检查：如果第一个像素的R值大于B值，可能是RGB格式
            #         if image[0, 0, 0] > image[0, 0, 2]:  # R > B
            #             display_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            #         else:
            #             display_image = image
            #     else:
            #         display_image = image
            # else:
            #     display_image = image
            # display_image = image
            display_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            # 调整窗口大小以适应屏幕
            # display_image_resized = cv2.resize(display_image, (640, 480))
            display_image_resized = display_image
            cv2.imshow(window_name, display_image_resized)
            cv2.waitKey(1)  # 短暂等待以显示图像

    def get_observation(self):
        """获取Rokae机械臂的观测数据 - 支持MP4视频源"""
        # 获取ROKAESR3的观测数据（用于关节状态和夹爪状态）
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
        
        # 转换为VLA模型期望的格式
        processed_obs["state.single_arm"] = np.array([joint_positions], dtype=np.float32)  # [1, 6]
        processed_obs["state.gripper"] = np.array([[gripper_state]], dtype=np.float32)    # [1, 1]
        
        # 处理相机图像 - 根据视频源选择不同的获取方式
        for cam_key in self.camera_keys:
            video_key = f"video.{cam_key}"
            
            if self.video_source == "mp4" : #or cam_key == "wrist":  # front wrist
                # 从MP4文件获取图像
                image = self._get_mp4_frame(cam_key)
                
                # 确保图像格式正确（640x480 RGB）
                if image.shape[0] != 480 or image.shape[1] != 640:
                    # 调整到正确尺寸
                    image = cv2.resize(image, (640, 480))
                
                # 确保是RGB格式
                if len(image.shape) == 3 and image.shape[2] == 3:
                    # 如果是BGR格式，转换为RGB
                    if image.dtype == np.uint8:
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    processed_obs[video_key] = image[np.newaxis, ...]  # [1, 480, 640, 3]
                else:
                    # 转换为RGB格式
                    if len(image.shape) == 2:  # 灰度图
                        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                    processed_obs[video_key] = image[np.newaxis, ...]  # [1, 480, 640, 3]

                self._display_video_frame(processed_obs[video_key][0], cam_key, "mp4")    
                print(f"从MP4获取 {cam_key} 图像: shape={image.shape}")
                
            else:
                # 从真实相机获取图像（原始逻辑）
                if cam_key in obs_dict and obs_dict[cam_key] is not None:
                    image = obs_dict[cam_key]
                    if len(image.shape) == 3:
                        # 使用原始分辨率640x480，不要调整大小
                        if image.shape[-1] == 3:  # HWC格式
                            if image.shape[0] == 480 and image.shape[1] == 640:
                                processed_obs[video_key] = image[np.newaxis, ...]  # [1, 480, 640, 3]
                            else:
                                resized_image = cv2.resize(image, (640, 480))
                                processed_obs[video_key] = resized_image[np.newaxis, ...]
                        else:  # CHW格式
                            if image.shape[0] == 3:  # C,H,W -> H,W,C
                                image_hwc = np.transpose(image, (1, 2, 0))
                                resized_image = cv2.resize(image_hwc, (640, 480))
                                processed_obs[video_key] = resized_image[np.newaxis, ...]
                    else:
                        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        resized_image = cv2.resize(rgb_image, (640, 480))
                        processed_obs[video_key] = resized_image[np.newaxis, ...]
                else:
                    # 返回黑色图像作为占位符
                    processed_obs[video_key] = np.zeros((1, 480, 640, 3), dtype=np.uint8)
                
                self._display_video_frame(processed_obs[video_key][0], cam_key, "real")
        
        # 添加语言指令 - 使用与训练时一致的格式
        # processed_obs["annotation.human.task_description"] = ["grasp bottle"]
        processed_obs["annotation.human.task_description"] = ["Grab tissue and place into box"]
        
        # 打印调试信息
        print("观测数据格式:")
        for key, value in processed_obs.items():
            if isinstance(value, np.ndarray):
                print(f"{key}: shape={value.shape}, dtype={value.dtype}")
            else:
                print(f"{key}: type={type(value)}")
        
        return processed_obs

    def execute_action(self, action_chunk):
        """使用ROKAESR3执行动作"""
        try:
            # 首先打印接收到的action_chunk内容
            print("=== 接收到的action_chunk内容 ===")
            for key, value in action_chunk.items():
                if isinstance(value, np.ndarray):
                    print(f"{key}: shape={value.shape}, dtype={value.dtype}")
                    # if value.size > 0:
                    #     print(f"  数据范围: min={value.min():.4f}, max={value.max():.4f}")
                    # else:
                    #     print(f"  数据范围: 空数组，无数据范围")
                else:
                    print(f"{key}: type={type(value)}, value={value}")
            print("================================")
            
            # 关节动作的实际范围
            arm_action_min = np.array([-175, -155, -175, -175, -175, -175])
            arm_action_max = np.array([ 175,  140,  135,  175,  175,  175])
            gripper_min = 0.0
            gripper_max = 1.0
            
            ACTIONSTEP = 16
            # ACTIONSTEP = 8
            for i in range(ACTIONSTEP):
                arm_action_actual = action_chunk["action.single_arm"][i]
                
                # 处理夹爪动作
                # gripper_action_actual = 0.0
                # gripper_action_actual = action_chunk["action.gripper"][i]

                # 处理夹爪动作 - 新逻辑：只要有一个大于0.5的值就设置为1，否则为0
                if "action.gripper" in action_chunk:
                    gripper_sequence = action_chunk["action.gripper"]
                    
                    # 检查整个夹爪动作序列中是否有大于0.5的值
                    if np.any(gripper_sequence > 0.5):
                        gripper_action_actual = 1.0
                    else:
                        gripper_action_actual = 0.0
                    
                    print(f"夹爪动作序列检查结果: 最大值={gripper_sequence.max():.4f}, 是否有>0.5的值={np.any(gripper_sequence > 0.5)}, 最终夹爪值={gripper_action_actual}")
                else:
                    gripper_action_actual = 0.0
                    print("警告: 未找到action.gripper，夹爪值设置为0")
                    
                # if "action.gripper" in action_chunk and action_chunk["action.gripper"].size > 0:
                #     gripper_sequence = action_chunk["action.gripper"]
                #     if gripper_sequence.ndim == 2 and gripper_sequence.shape[0] == 16:
                #         gripper_action_normalized = gripper_sequence[0, 0] if gripper_sequence.shape[1] > 0 else 0.0
                #     elif gripper_sequence.ndim == 1 and gripper_sequence.shape[0] == 16:
                #         gripper_action_normalized = gripper_sequence[0]
                #     else:
                #         print(f"警告: 意外的gripper_action形状: {gripper_sequence.shape}")
                #         gripper_action_normalized = 0.0
                
                # arm_action_actual = arm_action_normalized
                # gripper_action_actual = gripper_action_normalized
                # arm_action_actual = np.clip(arm_action_actual, arm_action_min, arm_action_max)
                # gripper_action_actual = np.clip(gripper_action_actual, gripper_min, gripper_max)
                
                # print(f"归一化动作 - 臂关节: {arm_action_normalized}, 夹爪: {gripper_action_normalized}")
                print(f"实际动作 - 臂关节: {arm_action_actual}, 夹爪: {gripper_action_actual}")
                
                # 使用ROKAESR3的send_action方法发送控制消息
                action_dict = {}
                
                # 添加臂关节动作
                arm_joint_names = self.config.ros2_interface.arm_joint_names
                for i, joint_name in enumerate(arm_joint_names):
                    if i < len(arm_action_actual):
                        joint_value = float(arm_action_actual[i])
                        action_dict[f"{joint_name}.pos"] = joint_value
                        print(f"关节 {joint_name}: {joint_value:.4f} 度")
                
                # 添加夹爪动作
                if self.config.ros2_interface.gripper_joint_name:
                    action_dict["gripper.pos"] = float(gripper_action_actual)
                    print(f"夹爪: {gripper_action_actual:.4f}")
                
                # 发送动作
                self.robot.send_action(action_dict)
                
                # # 添加小延迟
                import time
                time.sleep(0.2)
            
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

                # import time
                # time.sleep(2.0)
                
        except KeyboardInterrupt:
            print("程序终止")
        except Exception as e:
            print(f"运行过程中出错: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # 断开连接
            self.robot.disconnect()
            # 关闭MP4读取器
            for cap in self.mp4_readers.values():
                cap.release()

if __name__ == "__main__":
    # 使用MP4视频源
    client = RokaeRobotClient(
        host="localhost", 
        port=5555, 
        data_config_name="rokae_sr3",
        # video_source="mp4",  # 使用MP4文件作为视频源
        video_source="real",  # 使用MP4文件作为视频源
        # mp4_base_path="/home/yaoyh-4090/workspace/lerobot/demo_data/rokae_sr3_Tissue_1022/videos/chunk-000"
        mp4_base_path="/home/yaoyh-4090/workspace/lerobot/demo_data/rokae_sr3/videos/chunk-000"
    )
    client.run()