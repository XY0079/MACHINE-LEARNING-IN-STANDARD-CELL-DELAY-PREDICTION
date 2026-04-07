#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置文件：统一管理数据路径、模型路径、参数配置等

项目根目录说明：
- 默认根据本文件所在目录自动计算，迁移项目后无需修改。
- 若需强制指定根目录，可设置环境变量 PROJECT_ROOT（例如：set PROJECT_ROOT=E:\\OneDrive\\SIT\\EE 900\\project_mirror）
"""
import os
import sys
import io
from pathlib import Path

# 修复 Windows 控制台中文乱码（须在所有 print 之前执行）
def _fix_console_encoding():
    if sys.platform == "win32":
        try:
            import subprocess
            subprocess.run("chcp 65001 >nul", shell=True, capture_output=True)
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass
_fix_console_encoding()

# 项目根目录：优先使用环境变量，否则为 config.py 所在目录（迁移后自动适配）
_project_root_env = os.environ.get("PROJECT_ROOT")
PROJECT_ROOT = Path(_project_root_env).resolve() if _project_root_env else Path(__file__).resolve().parent

# 数据路径
DATA_DIR = PROJECT_ROOT / "DATA"
DATA_DIR.mkdir(exist_ok=True)

ALL_CSV_PATH = DATA_DIR / "all.csv"  # 原始数据集
FIT_CSV_PATH = PROJECT_ROOT / "fit_results.csv"  # 拟合参数（旧，按 cell）
ALL_MERGED_CSV_PATH = DATA_DIR / "all_merged.csv"  # 合并后的数据
SKY130_DOWNLOAD_DIR = DATA_DIR / "sky130_v0.15.2"  # 下载的原始数据

# Per-arc 数据与拟合（从 all_extracted_per_arc.csv 计算）
ALL_EXTRACTED_PER_ARC_CSV = DATA_DIR / "all_extracted_per_arc.csv"
FIT_RESULTS_PER_ARC_PATH = PROJECT_ROOT / "fit_results_per_arc.csv"  # 按 (cell, timing_arc) 拟合
TARGET_COLS = [
    "delay_rise_mean_ps",
    "delay_rise_max_ps",
    "delay_rise_count",
    "delay_fall_mean_ps",
    "delay_fall_max_ps",
    "delay_fall_count",
]

# 模型路径（注意：MODEL_DIR与models模块目录不同）
MODEL_PATH = PROJECT_ROOT / "ml_delay_model.pkl"  # 训练好的 ML 模型（per-arc 多目标）
MODEL_PATH_CATBOOST = PROJECT_ROOT / "ml_delay_model_catboost.pkl"  # CatBoost 版模型

# 报告输出路径
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# ML模型训练参数
ML_MODEL_CONFIG = {
    "n_estimators": 600,
    "learning_rate": 0.03,
    "num_leaves": 48,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "random_state": 42
}

# CatBoost 模型训练参数（调优以提升预测准确度）
CATBOOST_ML_MODEL_CONFIG = {
    "iterations": 2000,           # 增大迭代上限，配合早停自动选取最优轮数
    "learning_rate": 0.02,       # 略降学习率，提升泛化
    "depth": 7,                  # 略加深树以增强拟合能力
    "l2_leaf_reg": 3.0,          # L2 正则，减轻过拟合
    "subsample": 0.85,           # 行采样，增加随机性
    "colsample_bylevel": 0.85,   # 列采样
    "min_data_in_leaf": 10,      # 叶节点最小样本数，避免过拟合
    "random_state": 42,
    "verbose": 0,
}

# 训练参数
TRAIN_CONFIG = {
    "test_size": 0.2,
    "random_state": 42,
    "target_col": "delay_rise_mean_ps",  # 可改为 "delay_fall_mean_ps"
    "catboost_early_stopping_rounds": 80,  # 验证集指标连续 N 轮不提升则停止，提升泛化
}

# 特征列表
NUMERIC_FEATURES = ["voltage", "temperature", "leakage", "A", "Vth", "B", "alpha"]

# 融合模型默认参数
FUSION_DEFAULT_ALPHA = 0.5

# Sky130 GitHub仓库URL（备用方案）
SKY130_GITHUB_REPO = "https://github.com/gdsfactory/skywater130.git"
