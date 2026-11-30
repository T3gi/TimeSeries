import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import STL

from web_scraper import *

warnings.filterwarnings("ignore")

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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

    annual_temperature = data['Середньорічна']
    years = annual_temperature.index.values
    series = annual_temperature.values

    print("=== ОПИСОВА СТАТИСТИКА ===")
    print(annual_temperature.describe().round(3))
    print(f"Медіана: {np.median(series):.2f}, Асиметрія: {annual_temperature.skew():.3f}")

    adf_raw = adfuller(series)
    adf_diff = adfuller(np.diff(series))
    print(f"\nADF (вихідний ряд): stat={adf_raw[0]:.4f}, p-value={adf_raw[1]:.4f}")
    print(f"ADF (1-ші різниці): stat={adf_diff[0]:.4f}, p-value={adf_diff[1]:.6f}")

    stl = STL(series, period=11, robust=True).fit()

    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(years, series, color='#1f77b4', lw=1.5)
    axes[0].set_title('STL-декомпозиція часового ряду «Середньорічна температура» (1881–2025)', fontweight='bold')
    axes[0].set_ylabel('Вихідний ряд (°C)')
    axes[1].plot(years, stl.trend, color='#d62728', lw=2)
    axes[1].set_ylabel('Тренд (°C)')
    axes[2].plot(years, stl.seasonal, color='#2ca02c', lw=1.2)
    axes[2].set_ylabel('Циклічність (°C)')
    axes[3].bar(years, stl.resid, color='#7f7f7f', alpha=0.7)
    axes[3].set_ylabel('Залишки (°C)')
    axes[3].set_xlabel('Рік')
    for ax in axes:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    class MLPNet(nn.Module):
        """Багатошаровий перцептрон для часових вікон."""
        def __init__(self, window_size: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(window_size, 32),
                nn.Tanh(),
                nn.Dropout(0.15),
                nn.Linear(32, 16),
                nn.Tanh(),
                nn.Linear(16, 1)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x).squeeze(-1)


    class LSTMNet(nn.Module):
        """Двошарова рекурентна мережа LSTM."""
        def __init__(self, hidden_size: int = 32, num_layers: int = 2):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=1, hidden_size=hidden_size,
                num_layers=num_layers, batch_first=True, dropout=0.15
            )
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, 16),
                nn.Tanh(),
                nn.Linear(16, 1)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.lstm(x.unsqueeze(-1))
            return self.fc(out[:, -1, :]).squeeze(-1)


    class CNN1DNet(nn.Module):
        """Одномірна згорткова мережа 1D-CNN."""
        def __init__(self, window_size: int):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(4)
            )
            self.fc = nn.Sequential(
                nn.Flatten(),
                nn.Linear(32 * 4, 16),
                nn.Tanh(),
                nn.Linear(16, 1)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.conv(x.unsqueeze(1))).squeeze(-1)

    WINDOW = 10
    TEST_SIZE = 20        
    FORECAST_STEPS = 10   

    diffs = np.diff(series)
    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler.fit(diffs[:-TEST_SIZE].reshape(-1, 1))
    diffs_sc = scaler.transform(diffs.reshape(-1, 1)).flatten()

    def create_sequences(data: np.ndarray, window: int):
        X, y = [], []
        for i in range(len(data) - window):
            X.append(data[i:i + window])
            y.append(data[i + window])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    X_all, y_all = create_sequences(diffs_sc, WINDOW)
    sp = len(X_all) - TEST_SIZE
    X_tr, y_tr = X_all[:sp], y_all[:sp]
    X_te, y_te = X_all[sp:], y_all[sp:]

    models = {
        'MLP': MLPNet(WINDOW),
        'LSTM': LSTMNet(32, 2),
        '1D-CNN': CNN1DNet(WINDOW)
    }

    results = {}
    recent_drift = float(np.mean(diffs[-45:]))         
    mean_train_diff = float(np.mean(diffs[:-TEST_SIZE]))

    for name, model in models.items():
        set_seed(42)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.004, weight_decay=1e-3)
        criterion = nn.HuberLoss(delta=1.0)
        tr_hist, te_hist = [], []

        for _ in range(250):
            model.train()
            optimizer.zero_grad()
            loss = criterion(model(torch.tensor(X_tr)), torch.tensor(y_tr))
            loss.backward()
            optimizer.step()
            tr_hist.append(loss.item())

            model.eval()
            with torch.no_grad():
                te_hist.append(criterion(model(torch.tensor(X_te)), torch.tensor(y_te)).item())

        model.eval()
        with torch.no_grad():
            p_tr_sc = model(torch.tensor(X_tr)).numpy()
            p_te_sc = model(torch.tensor(X_te)).numpy()

        p_tr_diff = scaler.inverse_transform(p_tr_sc.reshape(-1, 1)).flatten()
        p_te_diff = scaler.inverse_transform(p_te_sc.reshape(-1, 1)).flatten()

        actual_tr = series[WINDOW + 1 : WINDOW + 1 + sp]
        pred_tr = series[WINDOW : WINDOW + sp] + p_tr_diff

        actual_te = series[WINDOW + sp + 1 :]
        pred_te = series[WINDOW + sp : -1] + p_te_diff

        curr_window = diffs_sc[-WINDOW:].copy()
        future_preds = []
        last_val = float(series[-1])
        with torch.no_grad():
            for _ in range(FORECAST_STEPS):
                inp = torch.tensor(curr_window.reshape(1, WINDOW), dtype=torch.float32)
                next_sc = model(inp).item()
                next_diff = scaler.inverse_transform([[next_sc]])[0, 0]
                adj_diff = (next_diff - mean_train_diff) + recent_drift
                last_val += adj_diff
                future_preds.append(last_val)
                curr_window = np.append(curr_window[1:], next_sc)

        results[name] = {
            'tr_hist': tr_hist,
            'te_hist': te_hist,
            'pred_tr': pred_tr,
            'pred_te': pred_te,
            'future': np.array(future_preds),
            'rmse_tr': np.sqrt(mean_squared_error(actual_tr, pred_tr)),
            'rmse_te': np.sqrt(mean_squared_error(actual_te, pred_te)),
            'mae_te': mean_absolute_error(actual_te, pred_te),
            'mape_te': np.mean(np.abs((actual_te - pred_te) / actual_te)) * 100,
            'r2_full': r2_score(np.concatenate([actual_tr, actual_te]), np.concatenate([pred_tr, pred_te]))
        }

    years_te = years[WINDOW + sp + 1 :]
    years_fut = np.arange(years[-1] + 1, years[-1] + 1 + FORECAST_STEPS)
    colors = {'MLP': '#1976d2', 'LSTM': '#e65100', '1D-CNN': '#7b1fa2'}
    styles = {'MLP': '-', 'LSTM': '--', '1D-CNN': '-.'}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw={'height_ratios': [1.3, 1]})
    ax1.plot(years, series, color='#212121', lw=1.6, label='Фактичні спостереження (1881–2025)')
    for name in ['MLP', 'LSTM', '1D-CNN']:
        r = results[name]
        ax1.plot(years_te, r['pred_te'], color=colors[name], linestyle=styles[name], lw=1.8, label=f'{name} (Тест 2006–2025)')
        ax1.plot(np.concatenate([[years[-1]], years_fut]), np.concatenate([[series[-1]], r['future']]),
                color=colors[name], linestyle=styles[name], marker='o', markersize=4, lw=2.0, label=f'{name} (Прогноз 2026–2035)')
    ax1.axvline(2005.5, color='gray', linestyle=':', lw=1.2)
    ax1.axvline(2025.5, color='red', linestyle='--', lw=1.3)
    ax1.axvspan(2025.5, 2035.5, color='#fff9c4', alpha=0.35, label='Зона екстраполяції (2026–2035)')
    ax1.set_title('Прогнозування часового ряду «Середньорічна» на ділянці та поза межами спостереження', fontweight='bold')
    ax1.set_ylabel('Температура (°C)')
    ax1.legend(loc='upper left', ncol=2, fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    mask_zoom = years >= 2000
    ax2.plot(years[mask_zoom], series[mask_zoom], color='#212121', marker='s', markersize=4, lw=1.8, label='Факт (2000–2025)')
    for name in ['MLP', 'LSTM', '1D-CNN']:
        r = results[name]
        ax2.plot(years_te, r['pred_te'], color=colors[name], linestyle=styles[name], lw=1.8)
        ax2.plot(np.concatenate([[years[-1]], years_fut]), np.concatenate([[series[-1]], r['future']]),
                color=colors[name], linestyle=styles[name], marker='o', markersize=5, lw=2.2)
    ax2.axvline(2025.5, color='red', linestyle='--', lw=1.3)
    ax2.axvspan(2025.5, 2035.5, color='#fff9c4', alpha=0.35)
    ax2.set_title('Деталізація тестової ділянки (2006–2025) та прогнозу (2026–2035)', fontweight='bold')
    ax2.set_xlabel('Рік')
    ax2.set_ylabel('Температура (°C)')
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for name in ['MLP', 'LSTM', '1D-CNN']:
        ax1.plot(results[name]['tr_hist'], color=colors[name], lw=1.8, label=f'{name} (Train)')
        ax1.plot(results[name]['te_hist'], color=colors[name], linestyle='--', lw=1.4, label=f'{name} (Val)')
    ax1.set_title('Динаміка функції втрат Huber Loss по епохах', fontweight='bold')
    ax1.set_xlabel('Епоха')
    ax1.set_ylabel('Huber Loss')
    ax1.legend(fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    metrics_names = ['RMSE (Test, °C)', 'MAE (Test, °C)', 'R² (Full)']
    x_pos = np.arange(len(metrics_names))
    width = 0.25
    for idx, name in enumerate(['MLP', 'LSTM', '1D-CNN']):
        r = results[name]
        vals = [r['rmse_te'], r['mae_te'], r['r2_full']]
        bars = ax2.bar(x_pos + (idx - 1) * width, vals, width, color=colors[name], label=name)
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f'{h:.3f}', xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(metrics_names, fontweight='bold')
    ax2.set_ylim(0, 1.4)
    ax2.set_title('Порівняння індикаторів якості моделей', fontweight='bold')
    ax2.legend()
    ax2.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()