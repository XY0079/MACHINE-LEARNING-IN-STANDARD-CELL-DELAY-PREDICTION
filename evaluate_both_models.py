#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一次性评估 CatBoost 与 LightGBM，并输出对比摘要。
用法: python evaluate_both_models.py [--test_data PATH]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_TEST_DATA = "DATA/all_extracted_per_arc.csv"


def run_evaluate(model: str, output_name: str, test_data: str) -> Path:
    """运行指定模型的评估，返回报告目录（含时间戳）下的 JSON 路径。"""
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "main_system.py"),
        "--mode", "evaluate",
        "--test_data", test_data,
        "--model", model,
        "--output_name", output_name,
    ]
    print(f"\n[运行] {' '.join(cmd)}\n")
    ret = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if ret.returncode != 0:
        raise RuntimeError(f"评估失败: {model} exit code {ret.returncode}")
    # 报告写在 REPORTS_DIR / <timestamp> / <output_name>.json，需找到最新目录
    subdirs = sorted(REPORTS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    for d in subdirs:
        if not d.is_dir():
            continue
        j = d / f"{output_name}.json"
        if j.exists():
            return j
    raise FileNotFoundError(f"未找到 {output_name}.json")


def load_metrics(json_path: Path) -> dict:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compare_metrics(cat_json: Path, lgb_json: Path):
    """从两份 JSON 中提取主要指标并打印对比表。"""
    cat = load_metrics(cat_json)
    lgb = load_metrics(lgb_json)
    comp = cat.get("comprehensive_metrics", {})
    lcomp = lgb.get("comprehensive_metrics", {})

    targets = ["delay_rise_mean_ps", "delay_rise_max_ps", "delay_fall_mean_ps", "delay_fall_max_ps"]
    print("\n" + "=" * 80)
    print("CatBoost vs LightGBM 评估对比（融合预测 final，alpha=0.5）")
    print("=" * 80)
    print(f"{'目标':<25} {'':<4} {'CatBoost MAE':<14} {'CatBoost R2':<12} {'LightGBM MAE':<14} {'LightGBM R2':<12} {'更优':<8}")
    print("-" * 80)
    for t in targets:
        c = comp.get(t, {}).get("final", {})
        l = lcomp.get(t, {}).get("final", {})
        c_mae = c.get("MAE")
        c_r2 = c.get("R2")
        l_mae = l.get("MAE")
        l_r2 = l.get("R2")
        if c_mae is None or l_mae is None:
            continue
        better = "LightGBM" if (l_r2 or 0) > (c_r2 or 0) else "CatBoost"
        print(f"{t:<25}     {c_mae:>10.2f}   {c_r2 or 0:>8.4f}     {l_mae:>10.2f}   {l_r2 or 0:>8.4f}     {better:<8}")
    print("-" * 80)
    # 主目标 delay_rise_mean_ps 的交叉验证稳定性
    cat_cv = cat.get("comprehensive_metrics", {}).get("delay_rise_mean_ps", {})
    lgb_cv = lgb.get("cross_validation", {})
    if "cross_validation" in cat and "cross_validation" in lgb:
        cv_cat = cat["cross_validation"]
        cv_lgb = lgb["cross_validation"]
        r2_cat = cv_cat.get("stability", {}).get("R2_mean")
        r2_lgb = cv_lgb.get("stability", {}).get("R2_mean")
        if r2_cat is not None and r2_lgb is not None:
            print(f"\n主目标 5 折交叉验证 R2 均值:  CatBoost {r2_cat:.4f}   LightGBM {r2_lgb:.4f}")
    print("\n报告路径:")
    print(f"  CatBoost:  {cat_json.parent} ({cat_json.name})")
    print(f"  LightGBM:  {lgb_json.parent} ({lgb_json.name})")
    print("=" * 80 + "\n")


def main():
    ap = argparse.ArgumentParser(description="评估 CatBoost 与 LightGBM 并对比")
    ap.add_argument("--test_data", default=DEFAULT_TEST_DATA, help="测试数据路径")
    args = ap.parse_args()
    test_data = args.test_data
    test_path = PROJECT_ROOT / test_data if not Path(test_data).is_absolute() else Path(test_data)
    if not test_path.exists():
        test_path = PROJECT_ROOT / "DATA" / "all_extracted_per_arc.csv"
    if not test_path.exists():
        print(f"错误: 测试数据不存在 {test_path}")
        sys.exit(1)
    test_data = str(test_path)

    print("1/2 评估 CatBoost ...")
    cat_json = run_evaluate("catboost", "evaluation_catboost", test_data)
    print("2/2 评估 LightGBM ...")
    lgb_json = run_evaluate("lgb", "evaluation_lgb", test_data)
    compare_metrics(cat_json, lgb_json)


if __name__ == "__main__":
    main()
