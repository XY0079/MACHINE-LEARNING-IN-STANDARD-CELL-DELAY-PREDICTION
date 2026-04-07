# MACHINE-LEARNING-IN-STANDARD-CELL-DELAY-PREDICTION
This project develops a unified system for predicting standard-cell delay at arbitrary supply voltages and recommending suitable cells based on timing constraints. 
# Delay Prediction and Cell Recommendation System

This is a per-arc multi-target delay prediction and cell recommendation project based on Sky130 data. It provides the following capabilities:

- Multi-target delay prediction: simultaneously predicts 6 target columns
- Cell recommendation: recommends candidate `cell`s based on a target delay
- System evaluation: generates JSON, CSV, HTML reports, and plots
- Dual-model support: `LightGBM` and `CatBoost`
- Alternative pipeline: `model3` provides an ML-only inference flow

## Environment Requirements

- Python 3.8+
- It is recommended to run the following commands in the project root directory

Install dependencies:

```bash
pip install -r requirements.txt

he current core dependencies in requirements.txt include:

numpy
pandas
scikit-learn
lightgbm
catboost
joblib
matplotlib
seaborn
scipy
Main Entry Points

The commonly used executable scripts in the current repository include:

main_system.py: main system entry, supports training, prediction, recommendation, and evaluation
model3/main_system.py: entry for model3, using the ML-only pipeline
evaluate_both_models.py: compares LightGBM and CatBoost in one run
run_verify.py: quickly verifies whether the main workflow can run properly
DATA/extract_lib_data.py: extracts training/evaluation data from PDK lib.json
Data and Model Files

The main system uses the following default data/model paths:

DATA/all.csv
DATA/all_extracted_per_arc.csv
fit_results_per_arc.csv
ml_delay_model.pkl
ml_delay_model_catboost.pkl
ml_delay_model_model3.pkl

Notes:

If the corresponding .pkl model files are not yet available in the repository, you need to run the training command first
fit_results_per_arc.csv is generated/updated during training by models/fit_per_arc.py
Prediction, recommendation, and evaluation mainly depend on DATA/all_extracted_per_arc.csv and the trained model files
Quick Start
1. Train the Main System Model

Train the default LightGBM model:

python main_system.py --train

Train the CatBoost model:

python main_system.py --train --model catboost
2. Delay Prediction

Use LightGBM by default:

python main_system.py --mode predict --cell "sky130_fd_sc_lp__inv_2" --voltage 1.80 --operating_condition ff_100C_1v95 --corner ff --timing_arc "A->Y"

Use CatBoost:

python main_system.py --mode predict --model catboost --cell "sky130_fd_sc_lp__inv_2" --voltage 1.80 --operating_condition ff_100C_1v95 --corner ff --timing_arc "A->Y"
3. Cell Recommendation
python main_system.py --mode recommend --voltage 1.80 --target_delay 220 --operating_condition ff_100C_1v95 --corner ff --timing_arc "A->Y" --topk 5

With keyword filtering:

python main_system.py --mode recommend --voltage 1.80 --target_delay 220 --timing_arc "A->Y" --include inv buf --exclude probe --topk 5
4. System Evaluation

Evaluate the prediction system:

python main_system.py --mode evaluate --test_data DATA/all_extracted_per_arc.csv

Evaluate the recommendation system:

python main_system.py --mode evaluate-recommend --test_data DATA/all_extracted_per_arc.csv

Run the full training and evaluation workflow:

python main_system.py --run-all
5. Compare LightGBM and CatBoost
python evaluate_both_models.py --test_data DATA/all_extracted_per_arc.csv
6. Use model3

Train model3:

python model3/main_system.py --train

Prediction:

python model3/main_system.py --mode predict --cell "sky130_fd_sc_lp__inv_2" --voltage 1.80

Recommendation:

python model3/main_system.py --mode recommend --voltage 1.80 --target_delay 220 --topk 5

Evaluation:

python model3/main_system.py --mode evaluate --test_data DATA/all_extracted_per_arc.csv
7. One-Click Verification
python run_verify.py

This script calls the prediction and recommendation commands of the main system and is suitable for quickly checking whether the current environment is runnable.

Data Extraction

If you need to re-extract data from the original Sky130 PDK lib.json, you can use:

python DATA/extract_lib_data.py

Export with one row per timing arc:

python DATA/extract_lib_data.py --per-arc --out DATA/all_extracted_per_arc.csv

For more details, see DATA/README.md.

Directory Structure
project_mirror/
├── config.py
├── main_system.py
├── evaluate_both_models.py
├── run_verify.py
├── requirements.txt
├── fit_results.csv
├── fit_results_per_arc.csv
├── DATA/
├── models/
├── model_catboost/
├── model3/
├── recommendation/
├── evaluation/
├── reports/
└── structure picture/
Output Results

Evaluation outputs are saved to reports/ by default, typically including:

*.json: complete metric data
*.csv: tabular metrics
*.html: visual evaluation reports
*.png: evaluation plots
Notes
main_system.py uses lgb as the default model
When --model catboost is used, the implementation in model_catboost will be loaded
model3 shares part of the evaluation modules with the main system, but uses a different inference pipeline
If prediction fails because the model file cannot be found, please run the corresponding training command first
