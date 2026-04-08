# Multi-Agent-Drone-Simulation
A Python-based multi-agent drone search and rescue simulation system.

# Multi-Agent Drone Search and Rescue Simulation
面向无人机集群搜索救援应用的 AI 智能体系统设计与实现

## 📖 Introduction / 项目简介
This project simulates a multi-agent system (MAS) for disaster search and rescue scenarios. It aims to evaluate the efficiency, fault tolerance, and coordination mechanisms of drone swarms in complex environments.
本项目基于纯 Python 构建，模拟了灾害救援场景下的多智能体协作系统。主要研究无人机集群在未知环境下的并行搜索、通信共享与容错调度能力。

## 🏗️ System Architecture / 系统架构
Based on a three-tier hierarchical design (三层架构设计):
1. **Environment Layer (环境层)**: Simulates a 2D grid map with targets (Survivors, Resources, Hazards) and obstacles.
2. **Agent Layer (智能体层)**: Independent drone agents equipped with Perception-Decision-Action loops and governed by Finite State Machines (FSM).
3. **Coordination Layer (协调层)**: A centralized coordinator for dynamic task reassignment and global status monitoring.

## ⚙️ Core Algorithms & Mechanisms / 核心机制
* **Finite State Machine (FSM)**: Drones transition between `IDLE`, `SEARCHING`, `RESCUING`, and `LOW_BATTERY` states.
* **Serpentine Search (割草式搜索)**: Efficient coverage strategy with obstacle-avoidance capabilities.
* **Pub-Sub Communication (发布-订阅通信)**: Supports both broadcasting (e.g., `TARGET_FOUND`) and point-to-point messaging (e.g., `TASK_ASSIGNMENT`).
* **Dynamic Reassignment**: The coordinator automatically reassigns unfinished regions if a drone reaches the low-battery threshold.

## 📊 Simulation Performance / 仿真性能
Under a 12×8 grid simulation with 3 drones and 5 targets:
* **Search Coverage (覆盖率)**: 88.3% 
* **Target Discovery Rate (目标发现率)**: 100% (2/2 Survivors rescued)
* **Average Efficiency (搜索效率)**: 0.49 cells/step

## 🚀 How to Run / 如何运行
Zero external dependencies required (纯 Python 标准库实现).
```bash
python multi_agent_drone_system.py
