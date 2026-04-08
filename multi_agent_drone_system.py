"""
多智能体无人机集群搜索救援系统
===============================
本系统模拟了一个面向灾难救援场景的AI智能体系统，包含：
1. 多个无人机智能体（感知、决策、行动）
2. 指挥中心智能体（任务分配、协调）
3. 智能体间通信机制
4. 协作决策与动态任务重分配
5. 可视化展示

作者：实验4
"""

import random
import time
import math
from typing import List, Tuple, Dict, Set, Optional
from dataclasses import dataclass, field
from enum import Enum
from collections import deque


# ==================== 消息与通信系统 ====================

class MessageType(Enum):
    """消息类型枚举"""
    TARGET_FOUND = "target_found"           # 发现目标
    HELP_REQUEST = "help_request"           # 请求支援
    REGION_COMPLETE = "region_complete"     # 区域搜索完成
    LOW_BATTERY = "low_battery"             # 电量不足
    STATUS_UPDATE = "status_update"         # 状态更新
    TASK_ASSIGNMENT = "task_assignment"     # 任务分配
    ACK = "acknowledgment"                  # 确认消息


@dataclass
class Message:
    """智能体间通信消息"""
    sender_id: int
    receiver_id: int  # -1 表示广播
    msg_type: MessageType
    content: Dict
    timestamp: int
    priority: int = 1  # 优先级，数字越大优先级越高


class CommunicationChannel:
    """通信信道：模拟智能体间的消息传递"""
    
    def __init__(self):
        self.message_queue: Dict[int, deque] = {}  # 每个智能体的消息队列
        self.broadcast_log: List[Message] = []     # 广播消息日志
        
    def register_agent(self, agent_id: int):
        """注册智能体到通信信道"""
        self.message_queue[agent_id] = deque()
        
    def send_message(self, message: Message):
        """发送消息"""
        if message.receiver_id == -1:
            # 广播消息
            self.broadcast_log.append(message)
            for agent_id in self.message_queue:
                if agent_id != message.sender_id:
                    self.message_queue[agent_id].append(message)
        else:
            # 点对点消息
            if message.receiver_id in self.message_queue:
                self.message_queue[message.receiver_id].append(message)
                
    def receive_messages(self, agent_id: int) -> List[Message]:
        """接收消息"""
        messages = list(self.message_queue.get(agent_id, []))
        if agent_id in self.message_queue:
            self.message_queue[agent_id].clear()
        # 按优先级排序
        return sorted(messages, key=lambda m: -m.priority)


# ==================== 环境模型 ====================

class TargetType(Enum):
    """目标类型"""
    SURVIVOR = "survivor"       # 幸存者（高优先级）
    RESOURCE = "resource"       # 资源点
    HAZARD = "hazard"          # 危险区域


@dataclass
class Target:
    """目标对象"""
    position: Tuple[int, int]
    target_type: TargetType
    priority: int
    discovered: bool = False
    rescued: bool = False


class Environment:
    """增强版环境模型"""
    
    def __init__(self, width: int, height: int, num_survivors: int = 3, 
                 num_resources: int = 2, num_hazards: int = 2):
        self.width = width
        self.height = height
        self.grid = [[0 for _ in range(width)] for _ in range(height)]
        self.targets: Dict[Tuple[int, int], Target] = {}
        self.obstacles: Set[Tuple[int, int]] = set()
        
        self._place_targets(num_survivors, num_resources, num_hazards)
        self._place_obstacles(num_obstacles=2)  # 减少障碍物
        
    def _place_targets(self, num_survivors: int, num_resources: int, num_hazards: int):
        """放置不同类型的目标"""
        positions_used = set()
        
        # 放置幸存者（高优先级）
        for _ in range(num_survivors):
            pos = self._get_random_position(positions_used)
            self.targets[pos] = Target(pos, TargetType.SURVIVOR, priority=3)
            positions_used.add(pos)
            
        # 放置资源点
        for _ in range(num_resources):
            pos = self._get_random_position(positions_used)
            self.targets[pos] = Target(pos, TargetType.RESOURCE, priority=2)
            positions_used.add(pos)
            
        # 放置危险区域
        for _ in range(num_hazards):
            pos = self._get_random_position(positions_used)
            self.targets[pos] = Target(pos, TargetType.HAZARD, priority=1)
            positions_used.add(pos)
            
    def _place_obstacles(self, num_obstacles: int):
        """放置障碍物"""
        for _ in range(num_obstacles):
            pos = self._get_random_position(self.obstacles | set(self.targets.keys()))
            self.obstacles.add(pos)
            
    def _get_random_position(self, exclude: Set[Tuple[int, int]]) -> Tuple[int, int]:
        """获取随机位置（排除已使用的位置）"""
        while True:
            x = random.randint(0, self.width - 1)
            y = random.randint(0, self.height - 1)
            if (x, y) not in exclude:
                return (x, y)
                
    def is_valid_position(self, x: int, y: int) -> bool:
        """检查位置是否有效"""
        return (0 <= x < self.width and 0 <= y < self.height and 
                (x, y) not in self.obstacles)
                
    def get_neighbors(self, x: int, y: int) -> List[Tuple[int, int]]:
        """获取相邻可达位置"""
        neighbors = []
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if self.is_valid_position(nx, ny):
                neighbors.append((nx, ny))
        return neighbors


# ==================== 无人机智能体 ====================

class DroneState(Enum):
    """无人机状态"""
    IDLE = "idle"
    SEARCHING = "searching"
    RESCUING = "rescuing"
    RETURNING = "returning"
    LOW_BATTERY = "low_battery"


class DroneAgent:
    """增强版无人机智能体"""
    
    def __init__(self, drone_id: int, init_pos: Tuple[int, int], 
                 env: Environment, comm_channel: CommunicationChannel):
        self.id = drone_id
        self.pos = init_pos
        self.env = env
        self.comm = comm_channel
        
        # 状态属性
        self.battery = 100
        self.state = DroneState.IDLE
        self.assigned_region: Optional[Tuple[int, int, int, int]] = None
        
        # 感知与记忆
        self.discovered_targets: List[Target] = []
        self.visited_cells: Set[Tuple[int, int]] = set()
        self.known_obstacles: Set[Tuple[int, int]] = set()
        
        # 协作属性
        self.helping_drone: Optional[int] = None
        self.current_task: Optional[str] = None
        
        # 路径规划
        self.planned_path: List[Tuple[int, int]] = []
        self.search_direction = "RIGHT"
        
        # 注册到通信信道
        self.comm.register_agent(drone_id)
        
    def perceive(self) -> Dict:
        """感知周围环境"""
        x, y = self.pos
        perception = {
            "position": self.pos,
            "battery": self.battery,
            "neighbors": self.env.get_neighbors(x, y),
            "target": None,
            "obstacle": False
        }
        
        # 检测目标
        if self.pos in self.env.targets:
            target = self.env.targets[self.pos]
            if not target.discovered:
                perception["target"] = target
                
        # 记录已访问
        self.visited_cells.add(self.pos)
        
        return perception
        
    def decide(self, perception: Dict, current_step: int) -> str:
        """决策：基于感知和内部状态选择动作"""
        # 处理接收到的消息
        self._process_messages(current_step)
        
        # 电量检查
        if self.battery <= 15:
            self.state = DroneState.LOW_BATTERY
            self._broadcast_low_battery(current_step)
            return "STAY"
            
        self.battery -= 0.5  # 降低电量消耗率
        
        # 发现目标时的处理
        if perception["target"]:
            target = perception["target"]
            target.discovered = True
            self.discovered_targets.append(target)
            self._broadcast_target_found(target, current_step)
            
            if target.target_type == TargetType.SURVIVOR:
                self.state = DroneState.RESCUING
                return "STAY"  # 停留进行救援
                
        # 如果正在协助其他无人机
        if self.helping_drone is not None:
            return self._move_to_help()
            
        # 正常搜索行为
        return self._search_behavior()
        
    def _search_behavior(self) -> str:
        """搜索行为：改进的割草式搜索，支持绕行"""
        if self.assigned_region is None:
            return "STAY"
            
        x, y = self.pos
        xmin, xmax, ymin, ymax = self.assigned_region
        
        # 检查是否完成区域搜索
        region_cells = {(i, j) for i in range(xmin, xmax+1) for j in range(ymin, ymax+1) 
                       if self.env.is_valid_position(i, j)}
        if region_cells.issubset(self.visited_cells):
            self.state = DroneState.IDLE
            return "STAY"
            
        # 割草式搜索
        if self.search_direction == "RIGHT":
            if x < xmax and self.env.is_valid_position(x + 1, y):
                return "RIGHT"
            elif y < ymax and self.env.is_valid_position(x, y + 1):
                self.search_direction = "LEFT"
                return "DOWN"
            elif x < xmax:  # 遇到障碍，尝试先下移再继续
                if y > ymin and self.env.is_valid_position(x, y - 1):
                    return "UP"
                elif y < ymax:
                    return "DOWN"
        else:  # LEFT
            if x > xmin and self.env.is_valid_position(x - 1, y):
                return "LEFT"
            elif y < ymax and self.env.is_valid_position(x, y + 1):
                self.search_direction = "RIGHT"
                return "DOWN"
            elif x > xmin:  # 遇到障碍，尝试绕行
                if y > ymin and self.env.is_valid_position(x, y - 1):
                    return "UP"
                elif y < ymax:
                    return "DOWN"
        
        # 如果还有未访问的格子，尝试移动到最近的未访问格子
        unvisited = region_cells - self.visited_cells
        if unvisited:
            # 找最近的未访问格子
            nearest = min(unvisited, key=lambda p: abs(p[0]-x) + abs(p[1]-y))
            nx, ny = nearest
            if nx > x and self.env.is_valid_position(x + 1, y):
                return "RIGHT"
            elif nx < x and self.env.is_valid_position(x - 1, y):
                return "LEFT"
            elif ny > y and self.env.is_valid_position(x, y + 1):
                return "DOWN"
            elif ny < y and self.env.is_valid_position(x, y - 1):
                return "UP"
        
        return "STAY"
                    
    def _move_to_help(self) -> str:
        """移动去协助其他无人机"""
        # 简化：向目标方向移动
        if not self.planned_path:
            self.helping_drone = None
            return self._search_behavior()
            
        next_pos = self.planned_path.pop(0)
        dx = next_pos[0] - self.pos[0]
        dy = next_pos[1] - self.pos[1]
        
        if dx > 0:
            return "RIGHT"
        elif dx < 0:
            return "LEFT"
        elif dy > 0:
            return "DOWN"
        elif dy < 0:
            return "UP"
        return "STAY"
        
    def _process_messages(self, current_step: int):
        """处理接收到的消息"""
        messages = self.comm.receive_messages(self.id)
        
        for msg in messages:
            if msg.msg_type == MessageType.TARGET_FOUND:
                # 记录其他无人机发现的目标
                pos = msg.content.get("position")
                if pos:
                    self.visited_cells.add(tuple(pos))
                    
            elif msg.msg_type == MessageType.HELP_REQUEST:
                # 响应求助（如果自己空闲且电量充足）
                if self.state == DroneState.IDLE and self.battery > 50:
                    target_pos = msg.content.get("position")
                    if target_pos:
                        self.helping_drone = msg.sender_id
                        self.planned_path = self._plan_path(self.pos, tuple(target_pos))
                        self._send_ack(msg.sender_id, current_step)
                        
            elif msg.msg_type == MessageType.TASK_ASSIGNMENT:
                # 接收新任务分配
                region = msg.content.get("region")
                if region:
                    self.assigned_region = tuple(region)
                    self.state = DroneState.SEARCHING
                    
    def _plan_path(self, start: Tuple[int, int], goal: Tuple[int, int]) -> List[Tuple[int, int]]:
        """简单路径规划（曼哈顿路径）"""
        path = []
        x, y = start
        gx, gy = goal
        
        while x != gx:
            x += 1 if gx > x else -1
            if self.env.is_valid_position(x, y):
                path.append((x, y))
                
        while y != gy:
            y += 1 if gy > y else -1
            if self.env.is_valid_position(x, y):
                path.append((x, y))
                
        return path
        
    def _broadcast_target_found(self, target: Target, step: int):
        """广播发现目标"""
        msg = Message(
            sender_id=self.id,
            receiver_id=-1,
            msg_type=MessageType.TARGET_FOUND,
            content={
                "position": target.position,
                "type": target.target_type.value,
                "priority": target.priority
            },
            timestamp=step,
            priority=target.priority
        )
        self.comm.send_message(msg)
        
    def _broadcast_low_battery(self, step: int):
        """广播电量不足"""
        msg = Message(
            sender_id=self.id,
            receiver_id=-1,
            msg_type=MessageType.LOW_BATTERY,
            content={"battery": self.battery, "position": self.pos},
            timestamp=step,
            priority=2
        )
        self.comm.send_message(msg)
        
    def _send_ack(self, receiver_id: int, step: int):
        """发送确认消息"""
        msg = Message(
            sender_id=self.id,
            receiver_id=receiver_id,
            msg_type=MessageType.ACK,
            content={"helping": True},
            timestamp=step
        )
        self.comm.send_message(msg)
        
    def execute_action(self, action: str) -> Tuple[int, int]:
        """执行动作并返回新位置"""
        x, y = self.pos
        
        if action == "UP" and self.env.is_valid_position(x, y - 1):
            y -= 1
        elif action == "DOWN" and self.env.is_valid_position(x, y + 1):
            y += 1
        elif action == "LEFT" and self.env.is_valid_position(x - 1, y):
            x -= 1
        elif action == "RIGHT" and self.env.is_valid_position(x + 1, y):
            x += 1
            
        self.pos = (x, y)
        return self.pos


# ==================== 指挥中心智能体 ====================

class CoordinatorAgent:
    """指挥中心智能体：负责全局协调与任务分配"""
    
    def __init__(self, env: Environment, drones: List[DroneAgent], 
                 comm_channel: CommunicationChannel):
        self.env = env
        self.drones = drones
        self.comm = comm_channel
        self.comm.register_agent(-99)  # 指挥中心ID
        
        # 全局状态
        self.discovered_survivors: List[Target] = []
        self.rescued_count = 0
        self.total_searched = 0
        
    def assign_initial_regions(self):
        """初始区域分配：按列划分"""
        num_drones = len(self.drones)
        col_per_drone = max(1, self.env.width // num_drones)
        
        for i, drone in enumerate(self.drones):
            xmin = i * col_per_drone
            xmax = self.env.width - 1 if i == num_drones - 1 else (i + 1) * col_per_drone - 1
            region = (xmin, xmax, 0, self.env.height - 1)
            drone.assigned_region = region
            drone.state = DroneState.SEARCHING
            
    def coordinate(self, step: int):
        """协调决策：处理消息并进行动态调整"""
        messages = self.comm.receive_messages(-99)
        
        for msg in messages:
            if msg.msg_type == MessageType.TARGET_FOUND:
                target_type = msg.content.get("type")
                if target_type == "survivor":
                    pos = tuple(msg.content.get("position"))
                    if pos in self.env.targets:
                        self.discovered_survivors.append(self.env.targets[pos])
                        
            elif msg.msg_type == MessageType.LOW_BATTERY:
                # 重新分配低电量无人机的任务
                self._reassign_task(msg.sender_id, step)
                
    def _reassign_task(self, low_battery_drone_id: int, step: int):
        """重新分配任务"""
        low_drone = None
        available_drones = []
        
        for drone in self.drones:
            if drone.id == low_battery_drone_id:
                low_drone = drone
            elif drone.state == DroneState.IDLE and drone.battery > 50:
                available_drones.append(drone)
                
        if low_drone and low_drone.assigned_region and available_drones:
            # 将任务分配给空闲无人机
            helper = available_drones[0]
            msg = Message(
                sender_id=-99,
                receiver_id=helper.id,
                msg_type=MessageType.TASK_ASSIGNMENT,
                content={"region": low_drone.assigned_region},
                timestamp=step,
                priority=2
            )
            self.comm.send_message(msg)
            
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        total_cells = self.env.width * self.env.height - len(self.env.obstacles)
        searched_cells = set()
        for drone in self.drones:
            searched_cells.update(drone.visited_cells)
            
        discovered_targets = sum(1 for t in self.env.targets.values() if t.discovered)
        survivors_found = sum(1 for t in self.env.targets.values() 
                             if t.discovered and t.target_type == TargetType.SURVIVOR)
        
        return {
            "total_cells": total_cells,
            "searched_cells": len(searched_cells),
            "search_progress": len(searched_cells) / total_cells * 100,
            "total_targets": len(self.env.targets),
            "discovered_targets": discovered_targets,
            "survivors_found": survivors_found,
            "total_survivors": sum(1 for t in self.env.targets.values() 
                                  if t.target_type == TargetType.SURVIVOR)
        }


# ==================== 可视化系统 ====================

class Visualizer:
    """文本可视化器"""
    
    SYMBOLS = {
        "unsearched": "·",
        "searched": "░",
        "obstacle": "█",
        "survivor": "S",
        "resource": "R",
        "hazard": "!",
        "discovered_survivor": "✓",
        "discovered_resource": "○",
        "discovered_hazard": "×"
    }
    
    @staticmethod
    def render(env: Environment, drones: List[DroneAgent], stats: Dict):
        """渲染当前状态"""
        # 创建显示网格
        display = [[Visualizer.SYMBOLS["unsearched"] for _ in range(env.width)] 
                   for _ in range(env.height)]
        
        # 标记已搜索区域
        for drone in drones:
            for (x, y) in drone.visited_cells:
                if 0 <= x < env.width and 0 <= y < env.height:
                    display[y][x] = Visualizer.SYMBOLS["searched"]
        
        # 标记障碍物
        for (x, y) in env.obstacles:
            display[y][x] = Visualizer.SYMBOLS["obstacle"]
            
        # 标记目标
        for pos, target in env.targets.items():
            x, y = pos
            if target.discovered:
                if target.target_type == TargetType.SURVIVOR:
                    display[y][x] = Visualizer.SYMBOLS["discovered_survivor"]
                elif target.target_type == TargetType.RESOURCE:
                    display[y][x] = Visualizer.SYMBOLS["discovered_resource"]
                else:
                    display[y][x] = Visualizer.SYMBOLS["discovered_hazard"]
            else:
                if target.target_type == TargetType.SURVIVOR:
                    display[y][x] = Visualizer.SYMBOLS["survivor"]
                elif target.target_type == TargetType.RESOURCE:
                    display[y][x] = Visualizer.SYMBOLS["resource"]
                else:
                    display[y][x] = Visualizer.SYMBOLS["hazard"]
                    
        # 标记无人机位置
        drone_colors = ["D0", "D1", "D2", "D3", "D4"]
        for i, drone in enumerate(drones):
            x, y = drone.pos
            display[y][x] = drone_colors[i % len(drone_colors)]
            
        # 打印网格
        print("\n" + "=" * 50)
        print("地图 (·:未搜索 ░:已搜索 █:障碍 S:幸存者 R:资源 !:危险)")
        print("-" * 50)
        
        # 打印列号
        header = "   " + " ".join(f"{i:2}" for i in range(env.width))
        print(header)
        
        for y, row in enumerate(display):
            print(f"{y:2} " + " ".join(f"{cell:2}" for cell in row))
            
        # 打印统计信息
        print("-" * 50)
        print(f"搜索进度: {stats['search_progress']:.1f}% "
              f"({stats['searched_cells']}/{stats['total_cells']})")
        print(f"发现目标: {stats['discovered_targets']}/{stats['total_targets']}")
        print(f"发现幸存者: {stats['survivors_found']}/{stats['total_survivors']}")
        
        # 打印无人机状态
        print("-" * 50)
        print("无人机状态:")
        for drone in drones:
            print(f"  {drone_colors[drone.id % len(drone_colors)]}: "
                  f"位置={drone.pos}, 电量={drone.battery}%, "
                  f"状态={drone.state.value}")
        print("=" * 50)


# ==================== 主仿真系统 ====================

class MultiAgentSimulation:
    """多智能体仿真系统"""
    
    def __init__(self, num_drones: int = 3, width: int = 15, height: int = 10,
                 num_survivors: int = 3, num_resources: int = 2, num_hazards: int = 2):
        # 初始化通信信道
        self.comm = CommunicationChannel()
        
        # 初始化环境
        self.env = Environment(width, height, num_survivors, num_resources, num_hazards)
        
        # 初始化无人机（从各自区域的左上角开始）
        self.drones: List[DroneAgent] = []
        col_per_drone = max(1, width // num_drones)
        for i in range(num_drones):
            # 每个无人机从其负责区域的左上角开始
            init_x = i * col_per_drone
            init_pos = (init_x, 0)
            drone = DroneAgent(i, init_pos, self.env, self.comm)
            self.drones.append(drone)
            
        # 初始化指挥中心
        self.coordinator = CoordinatorAgent(self.env, self.drones, self.comm)
        
        # 可视化器
        self.visualizer = Visualizer()
        
    def run(self, max_steps: int = 100, delay: float = 0.3, verbose: bool = True):
        """运行仿真"""
        print("\n" + "=" * 60)
        print("多智能体无人机集群搜索救援系统仿真")
        print("=" * 60)
        
        # 初始任务分配
        self.coordinator.assign_initial_regions()
        
        for step in range(max_steps):
            if verbose:
                print(f"\n>>> 步骤 {step + 1}/{max_steps}")
                
            # 1. 指挥中心协调
            self.coordinator.coordinate(step)
            
            # 2. 每个无人机执行感知-决策-行动循环
            for drone in self.drones:
                # 感知
                perception = drone.perceive()
                
                # 决策
                action = drone.decide(perception, step)
                
                # 行动
                drone.execute_action(action)
                
            # 3. 获取统计信息并可视化
            stats = self.coordinator.get_statistics()
            
            if verbose:
                self.visualizer.render(self.env, self.drones, stats)
                time.sleep(delay)
                
            # 4. 检查终止条件
            if stats["search_progress"] >= 95:
                print("\n✓ 搜索任务基本完成！")
                break
                
            if all(drone.battery <= 15 for drone in self.drones):
                print("\n✗ 所有无人机电量耗尽！")
                break
                
        # 最终报告
        self._print_final_report()
        
    def _print_final_report(self):
        """打印最终报告"""
        stats = self.coordinator.get_statistics()
        
        print("\n" + "=" * 60)
        print("仿真结束 - 最终报告")
        print("=" * 60)
        print(f"搜索覆盖率: {stats['search_progress']:.1f}%")
        print(f"发现目标数: {stats['discovered_targets']}/{stats['total_targets']}")
        print(f"发现幸存者: {stats['survivors_found']}/{stats['total_survivors']}")
        print("\n各无人机贡献:")
        for drone in self.drones:
            print(f"  无人机 {drone.id}: 搜索了 {len(drone.visited_cells)} 个格子, "
                  f"发现 {len(drone.discovered_targets)} 个目标")
        print("\n通信统计:")
        print(f"  广播消息数: {len(self.comm.broadcast_log)}")
        print("=" * 60)


# ==================== 程序入口 ====================

if __name__ == "__main__":
    # 创建并运行仿真
    sim = MultiAgentSimulation(
        num_drones=3,
        width=12,
        height=8,
        num_survivors=2,
        num_resources=2,
        num_hazards=1
    )
    
    # 运行仿真（设置delay=0可以快速运行）
    sim.run(max_steps=200, delay=0.1, verbose=True)
