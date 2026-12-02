import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


def extract_quarterly_series(file_path: str, sheet_name: str, row_label: str) -> pd.Series:
    """
    Витягує квартальний часовий ряд із заданого аркуша та рядка Excel-файлу.
    """
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    
    header_idx = df[df.apply(lambda r: '2005-Q2' in r.values, axis=1)].index[0]
    headers = df.iloc[header_idx]
    
    q_cols = [col for col, val in headers.items() if isinstance(val, str) and '-Q' in val]
    q_labels = [headers[col] for col in q_cols]
    
    target_rows = df[df.iloc[:, 1].astype(str).str.strip() == row_label.strip()]
    if target_rows.empty:
        raise ValueError(f"Показник '{row_label}' не знайдено на аркуші '{sheet_name}'")
    
    values = pd.to_numeric(target_rows.iloc[0][q_cols], errors='coerce').values
    time_index = pd.PeriodIndex(q_labels, freq='Q').to_timestamp()
    
    return pd.Series(values, index=time_index, name=row_label)


def analyze_time_series(df_ts: pd.DataFrame) -> pd.DataFrame:
    """
    Розраховує статистичні, трендові, кореляційні та структурні характеристики рядів.
    """
    metrics = []
    for col in df_ts.columns:
        s = df_ts[col].dropna()
        t = np.arange(len(s))
        
        slope, intercept, r_val, p_val, _ = stats.linregress(t, s.values)
        detrended = s.values - (intercept + slope * t)
        
        acf_1 = pd.Series(s.values).autocorr(lag=1)
        acf_4_detrended = pd.Series(detrended).autocorr(lag=4)
        
        cv = s.std() / s.mean()
        
        pre_crisis_mean = s[s.index < '2008-01-01'].mean()
        post_crisis_mean = s[s.index >= '2009-01-01'].mean()
        shift_pct = ((post_crisis_mean - pre_crisis_mean) / pre_crisis_mean) * 100
        
        metrics.append({
            "Процес": col,
            "Середнє": round(s.mean(), 1),
            "Медіана": round(s.median(), 1),
            "Ст. відхилення": round(s.std(), 1),
            "Коеф. варіації (CV)": round(cv, 3),
            "Нахил тренду (од./кв.)": round(slope, 1),
            "R² тренду": round(r_val**2, 3),
            "ACF(1)": round(acf_1, 3),
            "ACF(4) детренд.": round(acf_4_detrended, 3),
            "Зміна після 2008 (%)": round(shift_pct, 1)
        })
        
    return pd.DataFrame(metrics)


def plot_processes(df_ts: pd.DataFrame) -> None:
    """
    Візуалізує динаміку обраних процесів, лінійний тренд та ковзне середнє (4 квартали).
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        'Порівняльний аналіз 4 часових рядів із різними властивостями (2005-Q2 — 2014-Q1)',
        fontsize=14, fontweight='bold'
    )
    
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728']
    subtitles = [
        '1. Total mortgage sales\n(Макротренд + кризове падіння та стагнація)',
        '2. First-Time Buyers\n(Виражена квартальна сезонність + посткризове відновлення)',
        '3. Discounted variable rate\n(Нерівномірне згасання зі сплесками 2010–2011 рр.)',
        '4. Impaired credit history\n(Різкий структурний злам та майже повне зникнення)'
    ]
    
    for col, ax, color, title in zip(df_ts.columns, axes.flat, colors, subtitles):
        s = df_ts[col]
        t = np.arange(len(s))
        slope, intercept, _, _, _ = stats.linregress(t, s.values)
        trend = intercept + slope * t
        rolling_mean = s.rolling(window=4, center=True).mean()
        
        ax.plot(s.index, s.values, marker='o', markersize=4, linewidth=1.8, color=color, label='Фактичні значення')
        ax.plot(s.index, trend, linestyle='--', linewidth=1.5, color='black', alpha=0.7, label=f'Лінійний тренд (k={slope:.0f})')
        ax.plot(s.index, rolling_mean, linestyle=':', linewidth=2, color='purple', label='Ковзне середнє (4 кв.)')
        ax.axvline(pd.Timestamp('2008-07-01'), color='gray', linestyle='-.', alpha=0.6, label='Криза 2008-Q3')
        
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel('Кількість продажів (од.)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc='best')
        
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


if __name__ == "__main__":
    FILE_PATH = 'Data_Set_4.xlsx'
    
    selected_series = {
        "Total mortgage sales": ("1 Type of sale", "Total mortgage sales"),
        "First-Time Buyers": ("2 Loan purpose", "First Time Buyer"),
        "Discounted variable rate": ("3 Loan characteristics", "Discounted variable rate"),
        "Impaired credit history": (
            "4 Borrower characteristics",
            "Mortgages advanced to people with an impaired credit history"
        )
    }
    
    ts_data = {
        name: extract_quarterly_series(FILE_PATH, sheet, label)
        for name, (sheet, label) in selected_series.items()
    }
    df_series = pd.DataFrame(ts_data)
    
    summary_table = analyze_time_series(df_series)
    print(summary_table.to_string(index=False))
    
    plot_processes(df_series)