#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
主系统整合（per-arc 多目标）
整合所有模块，提供统一 CLI 与 predict_delays 入口
"""
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict

from config import (
    ALL_CSV_PATH,
    ALL_EXTRACTED_PER_ARC_CSV,
    DATA_DIR,
    MODEL_PATH,
    MODEL_PATH_CATBOOST,
    FIT_RESULTS_PER_ARC_PATH,
    TARGET_COLS,
)
from models.delay_predictor import DelayPredictor
from models.fusion_model import FusionModel
from recommendation.cell_recommender import CellRecommender
from evaluation.evaluator import SystemEvaluator
from evaluation.visualizer import EvaluationVisualizer
from evaluation.report_generator import ReportGenerator
from evaluation.recommendation_evaluator import RecommendationEvaluator


def _get_predictor(model: str):
    """根据 model 类型加载对应预测器。"""
    if model == "catboost":
        try:
            from model_catboost import DelayPredictorCatBoost
        except ModuleNotFoundError as e:
            if "catboost" in str(e).lower():
                raise SystemExit(
                    "使用 --model catboost 需要先安装 catboost。请运行:\n  pip install catboost"
                ) from e
            raise
        return DelayPredictorCatBoost.load(model_path=MODEL_PATH_CATBOOST)
    return DelayPredictor.load(model_path=MODEL_PATH)


def train_model(model: str = "lgb"):
    """训练 per-arc 模型：先拟合 fit_results_per_arc.csv，再训练 6 个 ML 模型。"""
    print("=" * 60)
    print("训练延迟预测模型（per-arc 多目标）" + (" [CatBoost]" if model == "catboost" else " [LightGBM]"))
    print("=" * 60)
    if model == "catboost":
        try:
            from model_catboost import DelayPredictorCatBoost
        except ModuleNotFoundError as e:
            if "catboost" in str(e).lower():
                raise SystemExit(
                    "使用 --model catboost 需要先安装 catboost。请运行:\n  pip install catboost"
                ) from e
            raise
        DelayPredictorCatBoost.train_ml_model(model_path=MODEL_PATH_CATBOOST)
    else:
        DelayPredictor.train_ml_model()


def predict_delays(
    cell: str,
    operating_condition: str,
    corner: str,
    voltage: float,
    temperature: float,
    timing_arc: str,
    leakage: float = 0.0,
    alpha: float = 0.5,
    model: str = "lgb",
) -> Dict[str, float]:
    """
    统一预测入口：根据基础已知数值预测 6 个目标。
    返回字典，键为 TARGET_COLS。
    """
    predictor = _get_predictor(model)
    fusion_model = FusionModel(predictor, alpha)
    return fusion_model.predict_fusion(
        cell, operating_condition, corner, voltage, temperature, timing_arc, leakage, alpha
    )


def predict_delay(
    cell: str,
    operating_condition: str,
    corner: str,
    voltage: float,
    temperature: float,
    timing_arc: str,
    alpha: float = 0.5,
    leakage: float = 0.0,
    model: str = "lgb",
):
    """延迟预测（CLI 打印 6 个目标）"""
    print("=" * 60)
    print("延迟预测（per-arc 多目标）" + (" [CatBoost]" if model == "catboost" else ""))
    print("=" * 60)
    result = predict_delays(
        cell, operating_condition, corner, voltage, temperature, timing_arc, leakage, alpha, model
    )
    print(f"\n[PREDICT] cell={cell}, op={operating_condition}, corner={corner}, V={voltage}V, T={temperature}, arc={timing_arc}")
    for col in TARGET_COLS:
        val = result.get(col)
        print(f"  {col} = {val}")
    print()


def recommend_cells(
    operating_condition: str,
    corner: str,
    voltage: float,
    temperature: float,
    timing_arc: str,
    target_delay: float,
    target_col: str = "delay_rise_mean_ps",
    include_keywords=None,
    exclude_keywords=None,
    top_k: int = 5,
    alpha: float = 0.5,
    leakage: float = 0.0,
    model: str = "lgb",
):
    """元件推荐（per-arc）"""
    print("=" * 60)
    print("元件推荐（per-arc）" + (" [CatBoost]" if model == "catboost" else ""))
    print("=" * 60)
    predictor = _get_predictor(model)
    fusion_model = FusionModel(predictor, alpha)
    recommender = CellRecommender(fusion_model)
    if include_keywords or exclude_keywords:
        rec = recommender.recommend_cells_filtered(
            operating_condition=operating_condition,
            corner=corner,
            voltage=voltage,
            temperature=temperature,
            timing_arc=timing_arc,
            target_delay=target_delay,
            target_col=target_col,
            include_keywords=include_keywords,
            exclude_keywords=exclude_keywords,
            top_k=top_k,
            alpha=alpha,
            leakage=leakage,
        )
    else:
        rec = recommender.recommend_cells(
            operating_condition=operating_condition,
            corner=corner,
            voltage=voltage,
            temperature=temperature,
            timing_arc=timing_arc,
            target_delay=target_delay,
            target_col=target_col,
            top_k=top_k,
            alpha=alpha,
            leakage=leakage,
        )
    print(f"\n[RECOMMEND] V={voltage}V, target_col={target_col}, target_delay={target_delay}ps")
    print(rec.to_string(index=False))
    print()


def evaluate_system(
    test_data_path: str,
    target_col: str = None,
    alpha: float = 0.5,
    output_name: str = None,
    model: str = "lgb",
):
    """系统评估并生成报告（含预测公式与多目标指标）"""
    print("=" * 60)
    print("系统评估" + (" [CatBoost]" if model == "catboost" else ""))
    print("=" * 60)
    predictor = _get_predictor(model)
    fusion_model = FusionModel(predictor, alpha)
    evaluator = SystemEvaluator(fusion_model)
    from config import REPORTS_DIR
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(REPORTS_DIR) / run_ts
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] 报告输出目录: {run_dir}")
    visualizer = EvaluationVisualizer(evaluator, run_dir)
    report_generator = ReportGenerator(evaluator, visualizer, reports_dir=run_dir)
    run_output_name = output_name or "evaluation_report"
    run_metrics_name = "evaluation_metrics" if output_name is None else output_name
    print("[INFO] 生成评估报告...")
    # 先生成 JSON/CSV，再生成 HTML，这样即使 HTML 或图表中途报错也能得到 JSON/CSV
    json_path = csv_path = html_path = None
    try:
        json_path = report_generator.generate_json_report(
            test_data_path, target_col, alpha, run_metrics_name
        )
    except Exception as e:
        print(f"[WARNING] JSON报告生成失败: {e}")
    try:
        csv_path = report_generator.generate_csv_metrics(
            test_data_path, target_col, alpha, run_metrics_name
        )
    except Exception as e:
        print(f"[WARNING] CSV报告生成失败: {e}")
    try:
        html_path = report_generator.generate_html_report(
            test_data_path, target_col, alpha, run_output_name
        )
    except Exception as e:
        print(f"[WARNING] HTML报告生成失败: {e}")
    print(f"\n[INFO] 评估完成！")
    if html_path:
        print(f"  - HTML报告: {html_path}")
    if json_path:
        print(f"  - JSON报告: {json_path}")
    if csv_path:
        print(f"  - CSV报告: {csv_path}")


def evaluate_recommendation(
    test_data_path: str,
    target_col: str = "delay_rise_mean_ps",
    alpha: float = 0.5,
    output_name: str = None,
    model: str = "lgb",
    max_queries: int = 500,
):
    """推荐系统评估：Hit@k、MRR、选择误差、keyword filtering 影响、与穷举基线对比"""
    print("=" * 60)
    print("推荐系统评估" + (" [CatBoost]" if model == "catboost" else ""))
    print("=" * 60)
    predictor = _get_predictor(model)
    fusion_model = FusionModel(predictor, alpha)
    rec_eval = RecommendationEvaluator(fusion_model)
    from config import REPORTS_DIR
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(REPORTS_DIR) / run_ts
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] 报告输出目录: {run_dir}")

    results = {}
    print("[INFO] 推荐主评估（Hit@k, MRR, 选择误差）...")
    results["main"] = rec_eval.evaluate_recommendation(
        test_data_path, target_col, alpha, max_queries=max_queries
    )
    print("[INFO] Keyword filtering 影响分析...")
    results["keyword_filtering"] = rec_eval.evaluate_keyword_filtering_impact(
        test_data_path, target_col, alpha, max_queries=300
    )
    print("[INFO] 与穷举基线对比...")
    results["vs_exhaustive"] = rec_eval.evaluate_vs_exhaustive_baseline(
        test_data_path, target_col, alpha, max_queries=300
    )

    def _sanitize_for_json(obj):
        import math
        if isinstance(obj, dict):
            return {k: _sanitize_for_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_for_json(x) for x in obj]
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        return obj

    out_name = output_name or "recommendation_metrics"
    json_path = run_dir / f"{out_name}.json"
    import json
    payload = _sanitize_for_json({
        "timestamp": run_ts,
        "test_data_path": test_data_path,
        "target_col": target_col,
        "alpha": alpha,
        "model": model,
        **results,
    })
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n[INFO] 推荐评估完成！")
    print(f"  - JSON: {json_path}")
    print("\n--- 主指标 ---")
    m = results["main"]
    if "error" not in m:
        for k, v in m.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")
    print("\n--- vs 穷举基线 ---")
    v = results["vs_exhaustive"]
    if "error" not in v:
        h1 = v.get("Hit@1_recommendation")
        print(f"  Hit@1 (推荐): {h1:.4f}" if isinstance(h1, (int, float)) else f"  Hit@1 (推荐): {h1}")
        print("  Hit@1 (穷举): 1.0")
        rho = v.get("rank_correlation_spearman_mean")
        print(f"  排序相关性(Spearman): {rho:.4f}" if isinstance(rho, (int, float)) else f"  排序相关性(Spearman): {rho}")


def run_all(model: str = "lgb"):
    """运行整个系统：训练 → 评估 → 输出报告。"""
    print("=" * 60)
    print("运行整个系统（训练 → 评估 → 报告）" + (" [CatBoost]" if model == "catboost" else ""))
    print("=" * 60)
    train_model(model=model)
    test_path = str(ALL_EXTRACTED_PER_ARC_CSV)
    if not Path(test_path).exists():
        test_path = str(ALL_CSV_PATH)
    evaluate_system(test_path, alpha=0.5, model=model)


def main():
    from config import REPORTS_DIR

    parser = argparse.ArgumentParser(
        description="延迟预测与元件推荐系统（per-arc 多目标）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main_system.py --train
  python main_system.py --train --model catboost
  python main_system.py --run-all
  python main_system.py --mode predict --cell "sky130_fd_sc_lp__inv_2" --voltage 1.80 --operating_condition ff_100C_1v95 --corner ff --timing_arc "A->Y"
  python main_system.py --mode recommend --voltage 1.80 --target_delay 220 --operating_condition ff_100C_1v95 --corner ff --timing_arc "A->Y" --topk 5
  python main_system.py --mode evaluate --test_data DATA/all_extracted_per_arc.csv
  python main_system.py --mode evaluate-recommend --test_data DATA/all_extracted_per_arc.csv
        """,
    )
    parser.add_argument("--model", choices=["lgb", "catboost"], default="lgb", help="ML 模型：lgb 或 catboost")
    parser.add_argument("--train", action="store_true", help="训练模型")
    parser.add_argument("--run-all", action="store_true", help="训练 + 评估 + 报告")
    parser.add_argument("--mode", choices=["predict", "recommend", "evaluate", "evaluate-recommend"], help="运行模式")
    parser.add_argument("--cell", type=str, help="单元名称")
    parser.add_argument("--voltage", type=float, help="电压 (V)")
    parser.add_argument("--operating_condition", type=str, default="ff_100C_1v95", help="工作条件")
    parser.add_argument("--corner", type=str, default="ff", help="corner")
    parser.add_argument("--timing_arc", type=str, default="", help="timing_arc 如 A->Y")
    parser.add_argument("--temperature", type=float, default=25.0, help="温度 (°C)")
    parser.add_argument("--leakage", type=float, default=0.0, help="泄漏电流")
    parser.add_argument("--target_delay", type=float, help="目标延迟 (ps)")
    parser.add_argument("--target_col", type=str, default="delay_rise_mean_ps", help="目标列名")
    parser.add_argument("--topk", type=int, default=5, help="推荐数量")
    parser.add_argument("--include", nargs="*", help="包含关键字")
    parser.add_argument("--exclude", nargs="*", help="排除关键字")
    parser.add_argument("--test_data", type=str, help="测试数据路径")
    parser.add_argument("--output_name", type=str, help="输出报告名称（不含扩展名）")
    parser.add_argument("--alpha", type=float, default=0.5, help="融合权重 (0-1)")
    args = parser.parse_args()

    model = getattr(args, "model", "lgb") or "lgb"
    if args.run_all:
        run_all(model=model)
        return
    if args.train:
        train_model(model=model)
        return
    if args.mode == "predict":
        if not args.cell or not args.voltage:
            parser.error("--mode predict 需要 --cell 和 --voltage")
        predict_delay(
            args.cell,
            args.operating_condition,
            args.corner,
            args.voltage,
            args.temperature,
            args.timing_arc,
            args.alpha,
            args.leakage,
            model,
        )
        return
    if args.mode == "recommend":
        if not args.voltage or not args.target_delay:
            parser.error("--mode recommend 需要 --voltage 和 --target_delay")
        recommend_cells(
            args.operating_condition,
            args.corner,
            args.voltage,
            args.temperature,
            args.timing_arc,
            args.target_delay,
            args.target_col,
            args.include,
            args.exclude,
            args.topk,
            args.alpha,
            args.leakage,
            model,
        )
        return
    if args.mode == "evaluate":
        if not args.test_data:
            parser.error("--mode evaluate 需要 --test_data")
        test_path = Path(args.test_data)
        if not test_path.exists():
            if args.test_data in ("all_extracted_per_arc.csv", "DATA/all_extracted_per_arc.csv"):
                test_path = ALL_EXTRACTED_PER_ARC_CSV
            elif args.test_data in ("all.csv", "DATA/all.csv"):
                test_path = ALL_CSV_PATH
            else:
                parser.error(f"测试数据文件不存在: {args.test_data}")
        evaluate_system(str(test_path), args.target_col, args.alpha, args.output_name, model)
        return
    if args.mode == "evaluate-recommend":
        if not args.test_data:
            parser.error("--mode evaluate-recommend 需要 --test_data")
        test_path = Path(args.test_data)
        if not test_path.exists():
            if args.test_data in ("all_extracted_per_arc.csv", "DATA/all_extracted_per_arc.csv"):
                test_path = ALL_EXTRACTED_PER_ARC_CSV
            elif args.test_data in ("all.csv", "DATA/all.csv"):
                test_path = ALL_CSV_PATH
            else:
                parser.error(f"测试数据文件不存在: {args.test_data}")
        evaluate_recommendation(
            str(test_path), args.target_col, args.alpha, args.output_name, model
        )
        return
    parser.print_help()


if __name__ == "__main__":
    main()
