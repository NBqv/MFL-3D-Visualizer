#!/usr/bin/env python3
"""MFL-3D-Visualizer: 一键运行入口"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

print("=" * 50)
print("MFL-3D-Visualizer")
print("=" * 50)
print()
print("请选择要运行的分支功能:")
print("  1) 数据加载 (data-ingestion)")
print("  2) 2D 重建 (2d-reconstruction)")
print("  3) 3D 网格生成 (3d-surface)")
print("  4) Blender 对比 (blender-compare)")
print("  5) 缺陷特征提取 (defect-features)")
print("  6) 用户数据适配 (user-data-adapter)")
print()

choice = input("输入数字 (1-6): ").strip()

modules = {
    "1": ("data_loader", "数据加载"),
    "2": ("reconstructor", "2D 重建"),
    "3": ("mesh_generator", "3D 网格生成"),
    "4": ("blender_integration", "Blender 对比"),
    "5": ("feature_extractor", "缺陷特征提取"),
    "6": ("user_adapter", "用户数据适配"),
}

if choice in modules:
    mod_name, mod_desc = modules[choice]
    print(f"\n正在运行: {mod_desc}...\n")
    try:
        exec(f"from src import {mod_name}")
        print(f"✅ {mod_desc} 模块已加载（功能仍在开发中）")
    except ImportError:
        print(f"⚠️   {mod_desc} 模块尚未实现")
else:
    print("无效输入")
