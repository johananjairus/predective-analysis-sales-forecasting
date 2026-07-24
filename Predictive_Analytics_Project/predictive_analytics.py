import os
import math
import csv
from datetime import datetime

# Define filepaths exactly as requested by the user
HISTORICAL_DATA_PATH = "data/historical_sales.csv"
ACTUAL_VS_PRED_PATH = "data/actual_vs_predicted.csv"
FORECAST_PATH = "outputs/future_sales_forecast.csv"
EVALUATION_PATH = "outputs/model_evaluation.csv"
TREND_PLOT_PATH = "outputs/historical_sales_trend.png"
ACT_VS_PRED_PLOT_PATH = "outputs/actual_vs_predicted.png"
FORECAST_PLOT_PATH = "outputs/future_sales_forecast.png"

# Make sure directories exist
os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Try importing the standard data science stack
try:
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
    
    STANDARD_STACK_AVAILABLE = True
    print("[INFO] Standard Data Science Stack (pandas, numpy, matplotlib, scikit-learn) is available.")
except ImportError as e:
    STANDARD_STACK_AVAILABLE = False
    print(f"[WARNING] Standard Stack load failed: {e}")
    print("[INFO] Falling back to Pure-Python High-Fidelity Data Science Engine.")

# =====================================================================
# PURE-PYTHON DATA SCIENCE ENGINE (FALLBACK)
# =====================================================================

# 1. Pure-Python Feature Scaler
class PurePythonScaler:
    """Standard Z-score feature scaler."""
    def __init__(self):
        self.means = []
        self.stds = []
        
    def fit_transform(self, X):
        n_samples = len(X)
        n_features = len(X[0])
        self.means = [sum(row[j] for row in X) / n_samples for j in range(n_features)]
        
        self.stds = []
        for j in range(n_features):
            variance = sum((row[j] - self.means[j]) ** 2 for row in X) / n_samples
            self.stds.append(math.sqrt(variance) if variance > 1e-12 else 1.0)
            
        return self.transform(X)
        
    def transform(self, X):
        return [[(row[j] - self.means[j]) / self.stds[j] for j in range(len(row))] for row in X]

# 2. Pure-Python Matrix Math for Multiple Linear Regression (OLS)
def transpose(A):
    return [list(x) for x in zip(*A)]

def matmul(A, B):
    m, n = len(A), len(A[0])
    p = len(B[0])
    result = [[0.0] * p for _ in range(m)]
    for i in range(m):
        for j in range(p):
            for k in range(n):
                result[i][j] += A[i][k] * B[k][j]
    return result

def invert_matrix(A):
    n = len(A)
    augmented = [row + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(A)]
    for i in range(n):
        pivot_row = i
        for r in range(i + 1, n):
            if abs(augmented[r][i]) > abs(augmented[pivot_row][i]):
                pivot_row = r
        if abs(augmented[pivot_row][i]) < 1e-12:
            raise ValueError("Matrix is singular and cannot be inverted. Check for multicollinearity.")
        augmented[i], augmented[pivot_row] = augmented[pivot_row], augmented[i]
        pivot = augmented[i][i]
        augmented[i] = [val / pivot for val in augmented[i]]
        for r in range(n):
            if r != i:
                factor = augmented[r][i]
                augmented[r] = [val - factor * val_i for val, val_i in zip(augmented[r], augmented[i])]
    return [row[n:] for row in augmented]

class PurePythonLinearRegression:
    """OLS Multiple Linear Regression in Pure Python."""
    def __init__(self):
        self.coef_ = None
        
    def fit(self, X, y):
        X_design = [[1.0] + row for row in X]
        y_col = [[val] for val in y]
        
        XT = transpose(X_design)
        XTX = matmul(XT, X_design)
        
        # Add tiny L2 ridge regularisation factor to diagonal for numerical stability
        for i in range(len(XTX)):
            XTX[i][i] += 1e-4
            
        XTX_inv = invert_matrix(XTX)
        XTy = matmul(XT, y_col)
        beta = matmul(XTX_inv, XTy)
        self.coef_ = [b[0] for b in beta]
        return self
        
    def predict(self, X):
        preds = []
        for row in X:
            pred = self.coef_[0] + sum(x * c for x, c in zip(row, self.coef_[1:]))
            preds.append(pred)
        return preds

# decision tree regressor
class PurePythonDecisionTreeRegressor:
    """Basic Regression Tree from scratch in Pure Python."""
    def __init__(self, max_depth=5, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def fit(self, X, y):
        self.tree = self._build_tree(X, y, depth=0)
        return self

    def _build_tree(self, X, y, depth):
        n_samples = len(X)
        if n_samples == 0:
            return 0.0
            
        mean_y = sum(y) / n_samples
        if depth >= self.max_depth or n_samples < self.min_samples_split:
            return mean_y

        best_feat, best_thresh, best_var_red = None, None, -1.0
        best_left_idx, best_right_idx = [], []
        
        current_variance = self._variance(y)
        n_features = len(X[0])
        
        for feat in range(n_features):
            feat_vals = [row[feat] for row in X]
            thresholds = set(feat_vals)
            for thresh in thresholds:
                left_idx = [i for i, val in enumerate(feat_vals) if val <= thresh]
                right_idx = [i for i, val in enumerate(feat_vals) if val > thresh]
                
                if len(left_idx) == 0 or len(right_idx) == 0:
                    continue
                    
                left_y = [y[i] for i in left_idx]
                right_y = [y[i] for i in right_idx]
                
                var_left = self._variance(left_y)
                var_right = self._variance(right_y)
                
                weight_left = len(left_y) / n_samples
                weight_right = len(right_y) / n_samples
                new_variance = weight_left * var_left + weight_right * var_right
                
                var_reduction = current_variance - new_variance
                if var_reduction > best_var_red:
                    best_var_red = var_reduction
                    best_feat = feat
                    best_thresh = thresh
                    best_left_idx = left_idx
                    best_right_idx = right_idx

        if best_var_red <= 1e-7:
            return mean_y

        left_child = self._build_tree([X[i] for i in best_left_idx], [y[i] for i in best_left_idx], depth + 1)
        right_child = self._build_tree([X[i] for i in best_right_idx], [y[i] for i in best_right_idx], depth + 1)
        
        return {
            "feature": best_feat,
            "threshold": best_thresh,
            "left": left_child,
            "right": right_child
        }

    def _variance(self, values):
        n = len(values)
        if n <= 1:
            return 0.0
        mean = sum(values) / n
        return sum((x - mean) ** 2 for x in values) / n

    def predict(self, X):
        return [self._predict_row(self.tree, row) for row in X]

    def _predict_row(self, node, row):
        if not isinstance(node, dict):
            return node
        if row[node["feature"]] <= node["threshold"]:
            return self._predict_row(node["left"], row)
        else:
            return self._predict_row(node["right"], row)

# 3. Pure-Python SVG Plotting Generator (Handles None gracefully)
def save_svg_chart(filepath, x_data, y_series_dict, title, xlabel, ylabel, show_area_dict=None):
    """Generates and saves a high-fidelity vector SVG plot, omitting None values."""
    width = 900
    height = 500
    padding = 70
    
    y_all = []
    for y_vals in y_series_dict.values():
        y_all.extend(y_vals)
    if show_area_dict:
        for area_pair in show_area_dict.values():
            y_all.extend(area_pair[0])
            y_all.extend(area_pair[1])
            
    y_all = [val for val in y_all if val is not None]
    
    ymin, ymax = min(y_all), max(y_all)
    yrange = ymax - ymin
    ymin = max(0.0, ymin - 0.05 * yrange)
    ymax = ymax + 0.1 * yrange
    
    n_points = len(x_data)
    
    def get_coords(i, val):
        x = padding + (i / (n_points - 1)) * (width - 2 * padding)
        y = height - padding - ((val - ymin) / (ymax - ymin)) * (height - 2 * padding)
        return x, y

    svg = []
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" style="background-color: #f8f9fa; font-family: sans-serif;">')
    
    svg.append('<g stroke="#dee2e6" stroke-width="1">')
    n_y_ticks = 6
    for t in range(n_y_ticks):
        val = ymin + (t / (n_y_ticks - 1)) * (ymax - ymin)
        _, y_coord = get_coords(0, val)
        svg.append(f'  <line x1="{padding}" y1="{y_coord}" x2="{width - padding}" y2="{y_coord}" />')
        svg.append(f'  <text x="{padding - 10}" y="{y_coord + 4}" fill="#495057" font-size="11" text-anchor="end">${val:,.0f}</text>')
    svg.append('</g>')
    
    svg.append('<g fill="#495057" font-size="10" text-anchor="middle">')
    step = max(1, n_points // 8)
    for i in range(0, n_points, step):
        x_coord, _ = get_coords(i, ymin)
        date_str = x_data[i]
        if isinstance(date_str, datetime):
            date_str = date_str.strftime("%b %Y")
        svg.append(f'  <text x="{x_coord}" y="{height - padding + 25}" transform="rotate(25, {x_coord}, {height - padding + 25})">{date_str}</text>')
    svg.append('</g>')
    
    if show_area_dict:
        for name, (lower_y, upper_y) in show_area_dict.items():
            points = []
            for i in range(n_points):
                if lower_y[i] is not None:
                    x, y = get_coords(i, lower_y[i])
                    points.append(f"{x},{y}")
            for i in range(n_points - 1, -1, -1):
                if upper_y[i] is not None:
                    x, y = get_coords(i, upper_y[i])
                    points.append(f"{x},{y}")
            if points:
                points_str = " ".join(points)
                svg.append(f'  <polygon points="{points_str}" fill="#d62728" fill-opacity="0.12" />')

    colors = ["#1e3a8a", "#ff7f0e", "#d62728", "#2ca02c", "#9467bd"]
    for idx, (name, y_vals) in enumerate(y_series_dict.items()):
        color = colors[idx % len(colors)]
        style = 'stroke-dasharray="5,5"' if "Predicted" in name or "Forecast" in name else ""
        points = []
        for i in range(len(y_vals)):
            if y_vals[i] is not None:
                x, y = get_coords(i, y_vals[i])
                points.append(f"{x},{y}")
        if points:
            points_str = " ".join(points)
            svg.append(f'  <polyline points="{points_str}" fill="none" stroke="{color}" stroke-width="2.5" {style} />')
            
            if n_points <= 30:
                for i in range(len(y_vals)):
                    if y_vals[i] is not None:
                        x, y = get_coords(i, y_vals[i])
                        svg.append(f'  <circle cx="{x}" cy="{y}" r="4" fill="{color}" />')

    svg.append(f'  <text x="{width / 2}" y="40" fill="#1e3a8a" font-size="18" font-weight="bold" text-anchor="middle">{title}</text>')
    svg.append(f'  <text x="{width / 2}" y="{height - 15}" fill="#212529" font-size="13" text-anchor="middle">{xlabel}</text>')
    svg.append(f'  <text x="20" y="{height / 2}" fill="#212529" font-size="13" text-anchor="middle" transform="rotate(-90, 20, {height / 2})">{ylabel}</text>')
    
    legend_x = padding + 10
    legend_y = 65
    for idx, name in enumerate(y_series_dict.keys()):
        color = colors[idx % len(colors)]
        svg.append(f'  <line x1="{legend_x}" y1="{legend_y}" x2="{legend_x + 25}" y2="{legend_y}" stroke="{color}" stroke-width="3" />')
        svg.append(f'  <text x="{legend_x + 32}" y="{legend_y + 4}" fill="#212529" font-size="11">{name}</text>')
        legend_x += 160
        
    svg.append('</svg>')
    
    with open(filepath, "w") as f:
        f.write("\n".join(svg))

# =====================================================================
# DATA GENERATION UTILITY
# =====================================================================
def get_synthetic_data():
    """Generates 72 months of store sales data."""
    import random
    random.seed(42)
    
    dates = []
    sales = []
    promo = []
    traffic = []
    holiday = []
    price = []
    
    start_year = 2020
    for i in range(72):
        month = (i % 12) + 1
        year = start_year + (i // 12)
        date_str = f"{year}-{month:02d}-01"
        dates.append(date_str)
        
        p = 4000 + 110 * i + random.normalvariate(0, 350)
        p = max(1000.0, min(15000.0, p))
        promo.append(p)
        
        t = 7000 + 0.95 * p + random.normalvariate(0, 500)
        t = max(2000.0, t)
        traffic.append(t)
        
        h = 1 if month in [11, 12] else 0
        holiday.append(h)
        
        pr = 100 + i * 0.12 + random.normalvariate(0, 1.0)
        price.append(pr)
        
        trend = 11000 + 130 * i
        month_effect = {
            1: -2500, 2: -2000, 3: -800, 4: 500, 5: 1200, 6: 1800,
            7: 3000, 8: 1000, 9: 600, 10: 1500, 11: 8000, 12: 12000
        }
        season = month_effect[month]
        promo_impact = 1.35 * (p - 4000)
        traffic_impact = 0.55 * (t - 7000)
        holiday_impact = 5000 * h
        
        s = trend + season + promo_impact + traffic_impact + holiday_impact + random.normalvariate(0, 1000)
        s = max(3000.0, s)
        sales.append(s)

    sales[8] = None
    promo[22] = None
    sales[45] = None
    sales[15] = sales[15] * 1.9

    return dates, sales, promo, traffic, holiday, price

# =====================================================================
# PIPELINE IMPLEMENTATION (PURE PYTHON)
# =====================================================================
def run_pure_python_pipeline():
    """Runs the entire predictive pipeline using the pure-Python fallback engine."""
    print("\n--- Running Pure-Python Pipeline ---")
    dates, sales, promo, traffic, holiday, price = get_synthetic_data()
    
    with open(HISTORICAL_DATA_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", "Sales", "Promotion_Budget", "Store_Traffic", "Holiday_Season", "Competitor_Price"])
        for i in range(72):
            writer.writerow([dates[i], sales[i] if sales[i] is not None else "", 
                             promo[i] if promo[i] is not None else "", traffic[i], holiday[i], price[i]])
    print(f"Historical raw dataset created at {HISTORICAL_DATA_PATH}")

    rows = []
    with open(HISTORICAL_DATA_PATH, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        for r in reader:
            rows.append({
                "Date": r[0],
                "Sales": float(r[1]) if r[1] else None,
                "Promotion_Budget": float(r[2]) if r[2] else None,
                "Store_Traffic": float(r[3]),
                "Holiday_Season": int(r[4]),
                "Competitor_Price": float(r[5])
            })
            
    # Interpolate missing values
    for col in ["Sales", "Promotion_Budget"]:
        for i in range(len(rows)):
            if rows[i][col] is None:
                prev_val, prev_idx = None, -1
                for p in range(i - 1, -1, -1):
                    if rows[p][col] is not None:
                        prev_val = rows[p][col]
                        prev_idx = p
                        break
                next_val, next_idx = None, -1
                for n in range(i + 1, len(rows)):
                    if rows[n][col] is not None:
                        next_val = rows[n][col]
                        next_idx = n
                        break
                if prev_val is not None and next_val is not None:
                    rows[i][col] = prev_val + (next_val - prev_val) * ((i - prev_idx) / (next_idx - prev_idx))
                elif prev_val is not None:
                    rows[i][col] = prev_val
                elif next_val is not None:
                    rows[i][col] = next_val

    # Outlier handling (IQR)
    all_sales = sorted([r["Sales"] for r in rows])
    q1 = all_sales[int(len(all_sales) * 0.25)]
    q3 = all_sales[int(len(all_sales) * 0.75)]
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    for r in rows:
        if r["Sales"] < lower_bound:
            r["Sales"] = lower_bound
        elif r["Sales"] > upper_bound:
            r["Sales"] = upper_bound

    # Feature engineering
    for i, r in enumerate(rows):
        dt = datetime.strptime(r["Date"], "%Y-%m-%d")
        r["Year"] = dt.year
        r["Month"] = dt.month
        r["Quarter"] = (dt.month - 1) // 3 + 1
        r["Trend_Index"] = i + 1

    # Trend Plot (SVG)
    hist_sales_vals = [r["Sales"] for r in rows]
    save_svg_chart(TREND_PLOT_PATH, dates, {"Historical Sales": hist_sales_vals}, 
                   "Historical Sales Trend (Monthly)", "Date", "Sales ($)")
    print(f"Historical sales trend chart saved to {TREND_PLOT_PATH}")

    features = ["Promotion_Budget", "Store_Traffic", "Holiday_Season", "Competitor_Price", "Year", "Month", "Quarter", "Trend_Index"]
    
    test_size = 12
    train_rows = rows[:-test_size]
    test_rows = rows[-test_size:]
    
    X_train_raw = [[r[f] for f in features] for r in train_rows]
    y_train = [r["Sales"] for r in train_rows]
    
    X_test_raw = [[r[f] for f in features] for r in test_rows]
    y_test = [r["Sales"] for r in test_rows]
    
    # Feature Scaling
    scaler = PurePythonScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    
    # Models
    model_lr = PurePythonLinearRegression().fit(X_train, y_train)
    model_dt = PurePythonDecisionTreeRegressor(max_depth=5).fit(X_train, y_train)
    
    preds_lr = model_lr.predict(X_test)
    preds_dt = model_dt.predict(X_test)
    
    def get_metrics(y_true, y_pred):
        mae = sum(abs(t - p) for t, p in zip(y_true, y_pred)) / len(y_true)
        mse = sum((t - p)**2 for t, p in zip(y_true, y_pred)) / len(y_true)
        rmse = math.sqrt(mse)
        mean_true = sum(y_true) / len(y_true)
        ss_tot = sum((t - mean_true)**2 for t in y_true)
        ss_res = sum((t - p)**2 for t, p in zip(y_true, y_pred))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        return mae, mse, rmse, r2

    mae_lr, mse_lr, rmse_lr, r2_lr = get_metrics(y_test, preds_lr)
    mae_dt, mse_dt, rmse_dt, r2_dt = get_metrics(y_test, preds_dt)
    
    print("\nModel Benchmark Leaderboard (Pure Python):")
    print(f" - Linear Regression: MAE=${mae_lr:.2f}, RMSE=${rmse_lr:.2f}, R2={r2_lr:.4f}")
    print(f" - Decision Tree:     MAE=${mae_dt:.2f}, RMSE=${rmse_dt:.2f}, R2={r2_dt:.4f}")
    
    # Write Leaderboard/Evaluation to CSV (exactly model_evaluation.csv)
    with open(EVALUATION_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "MAE", "MSE", "RMSE", "R2"])
        writer.writerow(["Linear Regression", mae_lr, mse_lr, rmse_lr, r2_lr])
        writer.writerow(["Decision Tree", mae_dt, mse_dt, rmse_dt, r2_dt])
    print(f"Model benchmark metrics saved to {EVALUATION_PATH}")
    
    # Select Best Model
    best_model_name = "Linear Regression" if rmse_lr < rmse_dt else "Decision Tree"
    best_model = model_lr if best_model_name == "Linear Regression" else model_dt
    best_preds = preds_lr if best_model_name == "Linear Regression" else preds_dt
    print(f"Champion model selected: {best_model_name}")

    # Save Actual vs Predicted CSV
    with open(ACTUAL_VS_PRED_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", "Actual", "Predicted"])
        for i in range(test_size):
            writer.writerow([test_rows[i]["Date"], y_test[i], best_preds[i]])
    print(f"Actual vs Predicted sales comparison saved to {ACTUAL_VS_PRED_PATH}")

    # Plot Actual vs Predicted Chart
    test_dates = [r["Date"] for r in test_rows]
    save_svg_chart(ACT_VS_PRED_PLOT_PATH, test_dates, 
                   {"Actual Sales": y_test, f"Predicted ({best_model_name})": best_preds},
                   f"Actual vs Predicted Sales ({best_model_name} Champion)", "Date", "Sales ($)")
    print(f"Actual vs Predicted chart saved to {ACT_VS_PRED_PLOT_PATH}")

    # Full Dataset Refit
    X_full_raw = [[r[f] for f in features] for r in rows]
    y_full = [r["Sales"] for r in rows]
    
    scaler_full = PurePythonScaler()
    X_full = scaler_full.fit_transform(X_full_raw)
    
    if best_model_name == "Linear Regression":
        best_model_full = PurePythonLinearRegression().fit(X_full, y_full)
    else:
        best_model_full = PurePythonDecisionTreeRegressor(max_depth=5).fit(X_full, y_full)

    # Forecasting next 24 months
    last_dt = datetime.strptime(dates[-1], "%Y-%m-%d")
    future_dates = []
    for f_idx in range(1, 25):
        m = last_dt.month - 1 + f_idx
        y = last_dt.year + (m // 12)
        m = (m % 12) + 1
        future_dates.append(f"{y}-{m:02d}-01")
        
    # Project Exogenous regressors
    hist_trend = list(range(1, 73))
    hist_promo = [r["Promotion_Budget"] for r in rows]
    
    mean_x = sum(hist_trend) / len(hist_trend)
    mean_y = sum(hist_promo) / len(hist_promo)
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(hist_trend, hist_promo))
    den = sum((x - mean_x)**2 for x in hist_trend)
    slope = num / den if den > 0 else 0.0
    intercept = mean_y - slope * mean_x
    
    future_promo = []
    future_traffic = []
    future_price = []
    future_holiday = []
    
    for f_idx in range(1, 25):
        t_idx = 72 + f_idx
        p_val = slope * t_idx + intercept
        p_val = max(1000.0, min(15000.0, p_val))
        future_promo.append(p_val)
        
        tr_val = 7000 + 0.95 * p_val
        future_traffic.append(tr_val)
        
        future_price.append(price[-1])
        f_dt = datetime.strptime(future_dates[f_idx - 1], "%Y-%m-%d")
        future_holiday.append(1 if f_dt.month in [11, 12] else 0)

    # Scale future features
    X_future_raw = []
    for f_idx in range(24):
        f_dt = datetime.strptime(future_dates[f_idx], "%Y-%m-%d")
        X_future_raw.append([
            future_promo[f_idx],
            future_traffic[f_idx],
            future_holiday[f_idx],
            future_price[f_idx],
            f_dt.year,
            f_dt.month,
            (f_dt.month - 1) // 3 + 1,
            72 + f_idx + 1
        ])
    
    X_future = scaler_full.transform(X_future_raw)
    forecast_vals = best_model_full.predict(X_future)
    
    # Residual error standard deviation
    residuals = [y - f for y, f in zip(y_full, best_model_full.predict(X_full))]
    res_mean = sum(residuals) / len(residuals)
    res_var = sum((r - res_mean)**2 for r in residuals) / len(residuals)
    res_std = math.sqrt(res_var)
    
    lower_ci = [max(0.0, f_val - 1.96 * res_std) for f_val in forecast_vals]
    upper_ci = [f_val + 1.96 * res_std for f_val in forecast_vals]
    
    # Save Forecast to CSV
    with open(FORECAST_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Date", "Forecast", "Lower_CI", "Upper_CI"])
        for i in range(24):
            writer.writerow([future_dates[i], forecast_vals[i], lower_ci[i], upper_ci[i]])
    print(f"Future forecast CSV saved to {FORECAST_PATH}")

    # Plot Forecast Chart
    combined_dates = dates + future_dates
    hist_sales_extended = hist_sales_vals + [None] * 24
    forecast_extended = [None] * 72 + forecast_vals
    lower_extended = [None] * 72 + lower_ci
    upper_extended = [None] * 72 + upper_ci
    
    save_svg_chart(FORECAST_PLOT_PATH, combined_dates, 
                   {"Historical Sales": hist_sales_extended, f"Forecasted ({best_model_name})": forecast_extended},
                   f"Sales Trend Forecast - Next 24 Months ({best_model_name})", "Date", "Sales ($)",
                   show_area_dict={"95% Confidence Interval": (lower_extended, upper_extended)})
    print(f"Future sales forecast chart saved to {FORECAST_PLOT_PATH}")
    
    print("\n--- Pure-Python Pipeline Successfully Executed! ---")

# =====================================================================
# STANDARD DATA SCIENCE PIPELINE (SCIKIT-LEARN)
# =====================================================================
def run_standard_pipeline():
    """Runs the entire predictive pipeline using standard sklearn/pandas tools."""
    print("\n--- Running Standard Data Science Pipeline ---")
    
    dates, sales, promo, traffic, holiday, price = get_synthetic_data()
    df_raw = pd.DataFrame({
        "Date": dates,
        "Sales": sales,
        "Promotion_Budget": promo,
        "Store_Traffic": traffic,
        "Holiday_Season": holiday,
        "Competitor_Price": price
    })
    df_raw.to_csv(HISTORICAL_DATA_PATH, index=False)
    print(f"Historical raw dataset created at {HISTORICAL_DATA_PATH}")
    
    df = df_raw.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(by="Date").reset_index(drop=True)
    df = df.drop_duplicates().reset_index(drop=True)
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method="linear").ffill().bfill()
    
    q1 = df["Sales"].quantile(0.25)
    q3 = df["Sales"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    df["Sales"] = np.clip(df["Sales"], lower_bound, upper_bound)
    
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Quarter"] = df["Date"].dt.quarter
    df["Trend_Index"] = np.arange(len(df)) + 1
    
    df.to_csv("data/historical_sales.csv", index=False)
    
    plt.figure(figsize=(12, 6))
    plt.plot(df["Date"], df["Sales"], marker='o', color="#1e3a8a", linewidth=2, label="Monthly Sales")
    plt.title("Historical Sales Trend (Monthly)", pad=15)
    plt.ylabel("Sales ($)")
    plt.xlabel("Date")
    plt.legend(loc="upper left")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(TREND_PLOT_PATH, dpi=150)
    plt.close()
    print(f"Historical sales trend chart saved to {TREND_PLOT_PATH}")
    
    feature_cols = ["Promotion_Budget", "Store_Traffic", "Holiday_Season", "Competitor_Price", "Year", "Month", "Quarter", "Trend_Index"]
    test_size = 12
    train_df = df.iloc[:-test_size].reset_index(drop=True)
    test_df = df.iloc[-test_size:].reset_index(drop=True)
    
    X_train, y_train = train_df[feature_cols], train_df["Sales"]
    X_test, y_test = test_df[feature_cols], test_df["Sales"]
    
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": GridSearchCV(
            DecisionTreeRegressor(),
            {"max_depth": [3, 5, 8], "min_samples_split": [2, 5]},
            cv=TimeSeriesSplit(n_splits=3)
        ),
        "Random Forest": GridSearchCV(
            RandomForestRegressor(random_state=42),
            {"max_depth": [5, 10], "n_estimators": [50, 100]},
            cv=TimeSeriesSplit(n_splits=3)
        ),
        "Gradient Boosting": GridSearchCV(
            GradientBoostingRegressor(random_state=42),
            {"max_depth": [3, 5], "n_estimators": [50, 100], "learning_rate": [0.05, 0.1]},
            cv=TimeSeriesSplit(n_splits=3)
        )
    }
    
    leaderboard = {}
    test_predictions = {}
    
    print("\nTraining and Benchmark Leaderboard:")
    for name, model in models.items():
        model.fit(X_train, y_train)
        best_est = model.best_estimator_ if hasattr(model, "best_estimator_") else model
        y_pred = best_est.predict(X_test)
        test_predictions[name] = y_pred
        
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        leaderboard[name] = {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}
        print(f" - {name}: MAE=${mae:.2f}, RMSE=${rmse:.2f}, R2={r2:.4f}")
        
    leaderboard_df = pd.DataFrame(leaderboard).T.sort_values(by="RMSE")
    # Save Leaderboard/Evaluation to CSV (exactly model_evaluation.csv)
    leaderboard_df.to_csv(EVALUATION_PATH, index_label="Model")
    print(f"Model benchmark metrics saved to {EVALUATION_PATH}")
    
    best_model_name = leaderboard_df.index[0]
    print(f"\nChampion model selected: {best_model_name}")
    
    act_vs_pred_df = pd.DataFrame({
        "Date": test_df["Date"].dt.strftime("%Y-%m-%d"),
        "Actual": y_test.values,
        "Predicted": test_predictions[best_model_name]
    })
    act_vs_pred_df.to_csv(ACTUAL_VS_PRED_PATH, index=False)
    print(f"Actual vs Predicted sales comparison saved to {ACTUAL_VS_PRED_PATH}")
    
    # Plot Actual vs Predicted
    plt.figure(figsize=(12, 6))
    plt.plot(test_df["Date"], y_test, label="Actual Sales", color="#1f77b4", linewidth=2.5, marker='o')
    plt.plot(test_df["Date"], test_predictions[best_model_name], label=f"Predicted ({best_model_name})",
             color="#ff7f0e", linewidth=2.5, linestyle="--", marker='s')
    plt.title(f"Actual vs Predicted Sales ({best_model_name} Champion)", pad=15)
    plt.ylabel("Sales ($)")
    plt.xlabel("Date")
    plt.legend(loc="upper left")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(ACT_VS_PRED_PLOT_PATH, dpi=150)
    plt.close()
    print(f"Actual vs Predicted chart saved to {ACT_VS_PRED_PLOT_PATH}")
    
    # Refit
    best_tuned = models[best_model_name].best_estimator_ if hasattr(models[best_model_name], "best_estimator_") else models[best_model_name]
    best_tuned.fit(df[feature_cols], df["Sales"])
    
    # Forecast
    last_date = df["Date"].max()
    future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), periods=24, freq="MS")
    
    hist_trend_idx = np.arange(1, len(df) + 1).reshape(-1, 1)
    promo_model = LinearRegression().fit(hist_trend_idx, df["Promotion_Budget"])
    future_trend_idx = np.arange(len(df) + 1, len(df) + 25).reshape(-1, 1)
    future_promo = promo_model.predict(future_trend_idx)
    future_promo = np.clip(future_promo, df["Promotion_Budget"].min(), df["Promotion_Budget"].max() * 1.5)
    
    X_traffic = np.column_stack([df["Promotion_Budget"].values, np.arange(1, len(df) + 1)])
    traffic_model = LinearRegression().fit(X_traffic, df["Store_Traffic"])
    future_traffic = traffic_model.predict(np.column_stack([future_promo, future_trend_idx]))
    future_traffic = np.clip(future_traffic, df["Store_Traffic"].min(), df["Store_Traffic"].max() * 1.5)
    
    future_price = np.full(24, df["Competitor_Price"].iloc[-1])
    
    future_df = pd.DataFrame({
        "Date": future_dates,
        "Promotion_Budget": future_promo,
        "Store_Traffic": future_traffic,
        "Holiday_Season": [1 if d.month in [11, 12] else 0 for d in future_dates],
        "Competitor_Price": future_price,
        "Year": future_dates.year,
        "Month": future_dates.month,
        "Quarter": future_dates.quarter,
        "Trend_Index": future_trend_idx.flatten()
    })
    
    future_preds = best_tuned.predict(future_df[feature_cols])
    
    residuals = df["Sales"].values - best_tuned.predict(df[feature_cols])
    residual_std = np.std(residuals)
    future_df["Forecast"] = future_preds
    future_df["Lower_CI"] = np.clip(future_preds - 1.96 * residual_std, 0, None)
    future_df["Upper_CI"] = np.clip(future_preds + 1.96 * residual_std, 0, None)
    
    future_df[["Date", "Forecast", "Lower_CI", "Upper_CI"]].to_csv(FORECAST_PATH, index=False)
    print(f"Future forecast CSV saved to {FORECAST_PATH}")
    
    # Plot forecast
    plt.figure(figsize=(14, 7))
    plt.plot(df["Date"], df["Sales"], label="Historical Sales", color="#1e3a8a", linewidth=2)
    plt.plot(future_df["Date"], future_df["Forecast"], label=f"Forecasted ({best_model_name})", color="#d62728", linewidth=2.5)
    plt.fill_between(future_df["Date"], future_df["Lower_CI"], future_df["Upper_CI"],
                     color="#d62728", alpha=0.15, label="95% Confidence Interval")
    
    plt.axvline(x=df["Date"].max(), color="gray", linestyle=":", alpha=0.8)
    plt.text(df["Date"].max(), plt.gca().get_ylim()[0] + (plt.gca().get_ylim()[1] - plt.gca().get_ylim()[0])*0.95,
             " Forecast Start", color="gray", fontstyle="italic")
             
    plt.title(f"Sales Trend Forecast - Next 24 Months ({best_model_name})", pad=15)
    plt.ylabel("Sales ($)")
    plt.xlabel("Date")
    plt.legend(loc="upper left")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(FORECAST_PLOT_PATH, dpi=150)
    plt.close()
    print(f"Future sales forecast chart saved to {FORECAST_PLOT_PATH}")
    
    print("\n--- Standard Pipeline Successfully Executed! ---")

# =====================================================================
# ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    if STANDARD_STACK_AVAILABLE:
        try:
            run_standard_pipeline()
        except Exception as ex:
            print(f"[ERROR] Standard Pipeline failed: {ex}")
            print("[INFO] Retrying with Pure-Python fallback...")
            run_pure_python_pipeline()
    else:
        run_pure_python_pipeline()
