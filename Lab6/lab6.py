import time
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss, acf
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt, ExponentialSmoothing

from web_scraper import *

warnings.filterwarnings("ignore")

def evaluate_kpis(y_true: np.ndarray, y_pred: np.ndarray, y_train_ref: np.ndarray) -> dict:
    """Розрахунок ключових показників ефективності (KPI) моделі."""
    err = y_true - y_pred
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    mape = np.mean(np.abs(err / y_true)) * 100
    smape = np.mean(2 * np.abs(err) / (np.abs(y_true) + np.abs(y_pred))) * 100
    naive_scale = np.mean(np.abs(np.diff(y_train_ref)))
    mase = mae / naive_scale if naive_scale != 0 else np.nan
    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE (%)': mape,
        'sMAPE (%)': smape,
        'MASE': mase
    }


def analyze_time_series(df: pd.DataFrame, target_col: str = 'Середньорічна') -> dict:
    """Етап 1: Дослідження даних (EDA) та виявлення властивостей часового ряду."""
    years = df['Рік'].values
    y = df[target_col].astype(float).values

    q1, q3 = np.percentile(y, [25, 75])
    iqr = q3 - q1
    outliers = df[(y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)][['Рік', target_col]]

    adf_stat, adf_p, _, _, _, _ = adfuller(y)
    kpss_stat, kpss_p, _, _ = kpss(y, regression='c', nlags='auto')

    slope, _, r_val, p_val_trend, _ = stats.linregress(years, y)
    acf_vals = acf(y, nlags=12)

    eda_summary = {
        'n_obs': len(y),
        'missing': int(df[target_col].isna().sum()),
        'mean': float(np.mean(y)),
        'median': float(np.median(y)),
        'std': float(np.std(y, ddof=1)),
        'min_val': float(np.min(y)),
        'min_year': int(years[np.argmin(y)]),
        'max_val': float(np.max(y)),
        'max_year': int(years[np.argmax(y)]),
        'skew': float(stats.skew(y)),
        'kurtosis': float(stats.kurtosis(y)),
        'outliers': outliers.to_dict('records'),
        'adf_stat': float(adf_stat),
        'adf_p': float(adf_p),
        'kpss_stat': float(kpss_stat),
        'kpss_p': float(kpss_p),
        'trend_per_decade': float(slope * 10),
        'trend_r2': float(r_val ** 2),
        'trend_p': float(p_val_trend),
        'acf_vals': acf_vals
    }
    return eda_summary


def select_best_model(y: np.ndarray, test_horizon: int = 15):
    """Етап 2: Порівняння та оптимальний вибір моделі експоненціального згладжування."""
    y_train, y_test = y[:-test_horizon], y[-test_horizon:]

    candidates = {
        'SES (Брауна)': lambda tr: SimpleExpSmoothing(
            tr, initialization_method='estimated'
        ).fit(optimized=True),
        'Holt Linear (Лінійний тренд)': lambda tr: Holt(
            tr, damped_trend=False, initialization_method='estimated'
        ).fit(optimized=True),
        'Holt Damped (Демпфований тренд)': lambda tr: Holt(
            tr, damped_trend=True, initialization_method='estimated'
        ).fit(optimized=True),
    }

    results = []
    fitted_train_models = {}

    for name, build_fn in candidates.items():
        model_tr = build_fn(y_train)
        fitted_train_models[name] = model_tr
        pred_test = model_tr.forecast(test_horizon)
        kpis = evaluate_kpis(y_test, pred_test, y_train)
        results.append({
            'Модель': name,
            'AIC': round(model_tr.aic, 2),
            'BIC': round(model_tr.bic, 2),
            **{k: round(v, 3) for k, v in kpis.items()}
        })

    comparison_df = pd.DataFrame(results)

    best_idx = comparison_df['AIC'].idxmin()
    best_model_name = comparison_df.loc[best_idx, 'Модель']
    final_model = candidates[best_model_name](y)

    return best_model_name, final_model, comparison_df, fitted_train_models


def run_pipeline(filepath: str = 'raw.csv', forecast_steps: int = 10, test_horizon: int = 15):
    df = pd.read_csv(filepath).sort_values('Рік').reset_index(drop=True)
    years = df['Рік'].values
    y = df['Середньорічна'].astype(float).values

    eda = analyze_time_series(df)
    print("=== 1. ВЛАСТИВОСТІ ВХІДНИХ ДАНИХ (1881–2025) ===")
    print(f"Спостережень: {eda['n_obs']}, Пропусків: {eda['missing']}")
    print(f"Середнє: {eda['mean']:.2f} °C | Медіана: {eda['median']:.2f} °C | Std: {eda['std']:.2f} °C")
    print(f"Min: {eda['min_val']:.1f} °C ({eda['min_year']} р.) | Max: {eda['max_val']:.1f} °C ({eda['max_year']} р.)")
    print(f"Викиди (IQR): {eda['outliers']}")
    print(f"ADF p-value = {eda['adf_p']:.4f}, KPSS p-value = {eda['kpss_p']:.4f} -> Ряд нестаціонарний")
    print(f"Тренд: +{eda['trend_per_decade']:.3f} °C / десятиліття (R²={eda['trend_r2']:.3f}, p={eda['trend_p']:.2e})")

    best_name, final_model, comp_df, val_models = select_best_model(y, test_horizon=test_horizon)
    print("\n=== 2. ПОРІВНЯННЯ АЛГОРИТМІВ НА ВАЛІДАЦІЇ (2011–2025) ===")
    print(comp_df.to_string(index=False))
    print(f"\n-> Оптимальна модель за критерієм AIC: {best_name}")

    smoothed = final_model.fittedvalues
    forecast = final_model.forecast(forecast_steps)
    future_years = np.arange(years[-1] + 1, years[-1] + 1 + forecast_steps)

    residuals = y - smoothed
    sigma_resid = np.std(residuals, ddof=2)
    alpha = final_model.params['smoothing_level']
    beta = final_model.params.get('smoothing_trend', 0.0)
    h = np.arange(1, forecast_steps + 1)
    forecast_std = sigma_resid * np.sqrt(
        1 + (h - 1) * (alpha ** 2 + alpha * beta * h + (1 / 6) * (beta ** 2) * h * (2 * h - 1))
    )
    ci_lower = forecast - 1.96 * forecast_std
    ci_upper = forecast + 1.96 * forecast_std

    kpis = evaluate_kpis(y, smoothed, y)
    shapiro_w, shapiro_p = stats.shapiro(residuals)

    print(f"\n=== 3. KPI ОБРАНОЇ МОДЕЛІ ({best_name}) ===")
    print(f"Параметри згладжування: alpha = {alpha:.4f}, beta = {beta:.4f}")
    for metric, val in kpis.items():
        print(f"  {metric}: {val:.3f}")
    print(f"  AIC: {final_model.aic:.2f} | BIC: {final_model.bic:.2f}")
    print(f"  Тест Шапіро-Уїлка на нормальність залишків: W={shapiro_w:.3f}, p={shapiro_p:.4f}")

    forecast_df = pd.DataFrame({
        'Рік': future_years,
        'Прогноз (°C)': np.round(forecast, 2),
        'Нижня межа 95% (°C)': np.round(ci_lower, 2),
        'Верхня межа 95% (°C)': np.round(ci_upper, 2)
    })
    print("\n=== 4. ЕКСТРАПОЛЯЦІЯ НА 2026–2035 РОКИ ===")
    print(forecast_df.to_string(index=False))

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), gridspec_kw={'height_ratios': [1.4, 1]})
    fig.suptitle('Експоненціальне згладжування та екстраполяція середньорічної температури (1881–2035)',
                 fontsize=14, fontweight='bold')

    ax1 = axes[0, 0]
    ax1.plot(years, y, color='#7f8c8d', alpha=0.65, linewidth=1.2, label='Фактичні дані')
    ax1.plot(years, smoothed, color='#1f77b4', linewidth=2.2,
             label=f'Згладжений ряд (Holt, α={alpha:.2f}, β={beta:.2f})')
    ax1.plot(future_years, forecast, color='#d62728', linestyle='--', marker='o', markersize=4,
             linewidth=2, label='Екстраполяція (2026–2035)')
    ax1.fill_between(future_years, ci_lower, ci_upper, color='#d62728', alpha=0.15, label='95% довірчий інтервал')
    ax1.set_title('Динаміка, згладжування та прогноз на 10 років')
    ax1.set_xlabel('Рік')
    ax1.set_ylabel('Температура (°C)')
    ax1.legend(loc='upper left', fontsize=9)

    ax2 = axes[0, 1]
    val_years = years[-test_horizon:]
    ax2.plot(years[-35:], y[-35:], color='#7f8c8d', marker='o', markersize=3, label='Фактичні дані')
    for m_name, m_fit in val_models.items():
        ax2.plot(val_years, m_fit.forecast(test_horizon), linewidth=1.8, label=m_name.split(' (')[0])
    ax2.axvline(val_years[0], color='black', linestyle=':', alpha=0.7, label='Початок тесту (2011)')
    ax2.set_title('Порівняння моделей на валідації (2011–2025)')
    ax2.set_xlabel('Рік')
    ax2.set_ylabel('Температура (°C)')
    ax2.legend(loc='upper left', fontsize=9)

    ax3 = axes[1, 0]
    ax3.plot(years, residuals, color='#2ca02c', linewidth=1, alpha=0.8)
    ax3.axhline(0, color='black', linestyle='--', linewidth=1)
    ax3.axhline(2 * sigma_resid, color='red', linestyle=':', alpha=0.6, label='±2σ межі')
    ax3.axhline(-2 * sigma_resid, color='red', linestyle=':', alpha=0.6)
    ax3.set_title('Залишки моделі (Факт − Згладжене)')
    ax3.set_xlabel('Рік')
    ax3.set_ylabel('Похибка (°C)')
    ax3.legend(loc='upper left', fontsize=9)

    ax4 = axes[1, 1]
    lags = np.arange(len(eda['acf_vals']))
    ax4.bar(lags, eda['acf_vals'], width=0.4, color='#34495e')
    conf = 1.96 / np.sqrt(len(y))
    ax4.axhline(conf, color='red', linestyle='--', linewidth=1, label='95% межа значущості')
    ax4.axhline(-conf, color='red', linestyle='--', linewidth=1)
    ax4.set_title('Автокореляція (ACF) вхідного ряду')
    ax4.set_xlabel('Лаг (роки)')
    ax4.set_ylabel('Кореляція')
    ax4.legend(loc='upper right', fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

if __name__ == '__main__':

    directory_name = 'output'

    if not os.path.exists(directory_name):
        os.mkdir(directory_name)

    print('Оберіть напрям досліджень:')
    print('1 - Парсинг сайту обсерваторії (старий) https://cgo-sreznevskyi.kiev.ua/index.php?fn=k_klimat&f=kyiv')
    print('2 - Парсинг сайту обсерваторії (новий) https://cgo-sreznevskyi.kyiv.ua/uk/diialnist/klimatolohichna/klimatychni-dani-po-kyievu')
    print('3 - Зчитування інформації з файлу')
    mode = int(input('mode:'))

    if (mode == 1):
        print('Обрано інформаційне джерело: https://cgo-sreznevskyi.kiev.ua/index.php?fn=k_klimat&f=kyiv')
        url = 'https://cgo-sreznevskyi.kiev.ua/index.php?fn=k_klimat&f=kyiv'
        directory_name += '/szo'
        if not os.path.exists(directory_name):
            os.mkdir(directory_name)
        Parser_URL_szo_old(url)
        input_file = 'raw.csv'
        input_directory = directory_name + '/' + input_file

    elif (mode == 2):
        print('Обрано інформаційне джерело: https://cgo-sreznevskyi.kyiv.ua/uk/diialnist/klimatolohichna/klimatychni-dani-po-kyievu')
        url = 'https://cgo-sreznevskyi.kyiv.ua/uk/diialnist/klimatolohichna/klimatychni-dani-po-kyievu'
        directory_name += '/szo'
        if not os.path.exists(directory_name):
            os.mkdir(directory_name)
        Parser_URL_szo_new(url)
        input_file = 'raw.csv'
        input_directory = directory_name + '/' + input_file

    elif (mode == 3):
        input_file = input('Введіть назву файлу(формату .csv): ')
        directory_name += f'/{input_file}'
        print(directory_name)
        if not os.path.exists(directory_name):
            print('Ви ввели неправильну назву файлу')
            exit()
        else:
            input_directory = directory_name

    else:
        print('Неправильний варіант')
        exit()

    data = pd.read_csv(input_directory, index_col = 0)
    print(data)

    run_pipeline(input_directory)