import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

# 출력 폴더 생성
os.makedirs('output', exist_ok=True)

# 데이터 로드
df = pd.read_parquet('chart_day/BTC_KRW.parquet')

# 초기 설정
INITIAL_CAPITAL = 1  # 1원
SLIPPAGE = 0.002     # 0.2%

# 데이터 확인
print("="*50)
print("데이터 로드 완료")
print("="*50)
print(f"데이터 기간: {df.index.min()} ~ {df.index.max()}")
print(f"총 {len(df)}일")
print(f"컬럼: {list(df.columns)}")
print()

# === 기술적 지표 계산 ===
print("기술적 지표 계산 중...")

# RSI(15) 계산 - EWM 방식
def calculate_rsi(data, period=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).ewm(span=period, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(span=period, adjust=False).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

df['rsi15'] = calculate_rsi(df['close'], period=15)

# EMA(3), EMA(25) 계산
df['ema3'] = df['close'].ewm(span=3, adjust=False).mean()
df['ema25'] = df['close'].ewm(span=25, adjust=False).mean()

# Momentum(10) 계산 - 10일 전 대비 수익률 (%)
df['mom10'] = ((df['close'] - df['close'].shift(10)) / df['close'].shift(10)) * 100

# 수익률 계산
df['returns'] = df['close'].pct_change()

# === 전략 시그널 생성 ===
print("전략 시그널 생성 중...")

# 전일 지표로 당일 포지션 결정 (Look-Ahead Bias 방지)
df['signal'] = (
    (df['rsi15'].shift(1) >= 53) &
    (df['ema3'].shift(1) > df['ema25'].shift(1)) &
    (df['mom10'].shift(1) >= -5)
).astype(int)

# 전략 수익률 계산
df['strategy_returns'] = df['signal'] * df['returns']

# 슬리피지 적용 (포지션 변화 시)
df['position_change'] = df['signal'].diff().abs()
df['slippage_cost'] = df['position_change'] * SLIPPAGE * df['returns'].abs()
df['strategy_returns_with_slippage'] = df['strategy_returns'] - df['slippage_cost']

# 전략 자산 곡선 계산
df['strategy_equity'] = INITIAL_CAPITAL * (1 + df['strategy_returns_with_slippage']).cumprod()

# === 벤치마크 전략 (전일종가 > SMA30) ===
print("벤치마크 전략 계산 중...")

# SMA30 계산
df['sma30'] = df['close'].rolling(window=30).mean()

# 벤치마크 시그널: 전일 종가 > 전일 SMA30
df['benchmark_signal'] = (df['close'].shift(1) > df['sma30'].shift(1)).astype(int)

# 벤치마크 수익률
df['benchmark_returns'] = df['benchmark_signal'] * df['returns']

# 벤치마크 슬리피지 적용
df['benchmark_position_change'] = df['benchmark_signal'].diff().abs()
df['benchmark_slippage_cost'] = df['benchmark_position_change'] * SLIPPAGE * df['returns'].abs()
df['benchmark_returns_with_slippage'] = df['benchmark_returns'] - df['benchmark_slippage_cost']

# 벤치마크 자산 곡선
df['benchmark_equity'] = INITIAL_CAPITAL * (1 + df['benchmark_returns_with_slippage']).cumprod()

# Buy & Hold 자산 곡선
df['buyhold_equity'] = INITIAL_CAPITAL * (1 + df['returns']).cumprod()

# === Drawdown 계산 ===
print("Drawdown 계산 중...")

# NaN 값 처리 (forward fill)
df['strategy_equity'] = df['strategy_equity'].ffill().fillna(INITIAL_CAPITAL)
df['benchmark_equity'] = df['benchmark_equity'].ffill().fillna(INITIAL_CAPITAL)

# 전략 Drawdown
strategy_cummax = df['strategy_equity'].cummax()
# cummax가 0이 되는 것을 방지
strategy_cummax = strategy_cummax.replace(0, INITIAL_CAPITAL)
df['strategy_drawdown'] = ((df['strategy_equity'] - strategy_cummax) / strategy_cummax * 100).clip(lower=-100)

# 벤치마크 Drawdown
benchmark_cummax = df['benchmark_equity'].cummax()
benchmark_cummax = benchmark_cummax.replace(0, INITIAL_CAPITAL)
df['benchmark_drawdown'] = ((df['benchmark_equity'] - benchmark_cummax) / benchmark_cummax * 100).clip(lower=-100)

# === 성과 지표 계산 ===
print("성과 지표 계산 중...")

# 전략 성과 지표
strategy_total_return = df['strategy_equity'].iloc[-1] / INITIAL_CAPITAL
total_days = (df.index[-1] - df.index[0]).days
years = total_days / 365.25
strategy_cagr = (df['strategy_equity'].iloc[-1] / INITIAL_CAPITAL) ** (1 / years) - 1
strategy_mdd = df['strategy_drawdown'].min()

# Sharpe Ratio (연율화, 무위험수익률 0 가정)
strategy_sharpe = (df['strategy_returns_with_slippage'].mean() / df['strategy_returns_with_slippage'].std()) * np.sqrt(365) if df['strategy_returns_with_slippage'].std() != 0 else 0

# 벤치마크 성과 지표
benchmark_total_return = df['benchmark_equity'].iloc[-1] / INITIAL_CAPITAL
benchmark_cagr = (df['benchmark_equity'].iloc[-1] / INITIAL_CAPITAL) ** (1 / years) - 1
benchmark_mdd = df['benchmark_drawdown'].min()
benchmark_sharpe = (df['benchmark_returns_with_slippage'].mean() / df['benchmark_returns_with_slippage'].std()) * np.sqrt(365) if df['benchmark_returns_with_slippage'].std() != 0 else 0

# Buy & Hold 성과 지표
buyhold_total_return = df['buyhold_equity'].iloc[-1] / INITIAL_CAPITAL
buyhold_cagr = (df['buyhold_equity'].iloc[-1] / INITIAL_CAPITAL) ** (1 / years) - 1

# 거래 횟수
num_trades = df['position_change'].sum()

print()
print("="*50)
print("백테스트 결과")
print("="*50)
print(f"\n[전략: RSI(15)>=53 AND EMA(3)>EMA(25) AND Mom(10)>=-5]")
print(f"Total Return: {strategy_total_return:.2f}x")
print(f"CAGR: {strategy_cagr:.2%}")
print(f"MDD: {strategy_mdd:.2f}%")
print(f"Sharpe Ratio: {strategy_sharpe:.2f}")
print(f"거래 횟수: {int(num_trades)}회")
print(f"최종 자산: {df['strategy_equity'].iloc[-1]:,.0f}원")

print(f"\n[벤치마크: 전일종가 > SMA30]")
print(f"Total Return: {benchmark_total_return:.2f}x")
print(f"CAGR: {benchmark_cagr:.2%}")
print(f"MDD: {benchmark_mdd:.2f}%")
print(f"Sharpe Ratio: {benchmark_sharpe:.2f}")

print(f"\n[Buy & Hold]")
print(f"Total Return: {buyhold_total_return:.2f}x")
print(f"CAGR: {buyhold_cagr:.2%}")

print()

# === 월별 수익률 계산 ===
print("월별 수익률 계산 중...")

# 전략 월별 수익률
strategy_monthly = df['strategy_returns_with_slippage'].resample('ME').apply(lambda x: (1 + x).prod() - 1) * 100
strategy_monthly_pivot = strategy_monthly.groupby([strategy_monthly.index.year, strategy_monthly.index.month]).sum().unstack()
strategy_monthly_pivot.columns = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

# === 시각화 ===
print("시각화 생성 중...")

plt.style.use('seaborn-v0_8-darkgrid')
fig = plt.figure(figsize=(16, 14))
gs = fig.add_gridspec(3, 1, height_ratios=[2, 1, 2], hspace=0.3)

# Subplot 1: 누적 자산 곡선 (로그 스케일)
ax1 = fig.add_subplot(gs[0])
ax1.plot(df.index, df['strategy_equity'], label='Strategy (RSI+EMA+Mom)', linewidth=2, color='#2E86AB')
ax1.plot(df.index, df['benchmark_equity'], label='Benchmark (SMA30)', linewidth=2, alpha=0.7, color='#A23B72')
ax1.plot(df.index, df['buyhold_equity'], label='Buy & Hold', linewidth=2, alpha=0.5, color='#F18F01', linestyle='--')
ax1.set_yscale('log')
ax1.set_ylabel('Cumulative Returns (KRW, log scale)', fontsize=12, fontweight='bold')
ax1.set_title('BTC Backtest: RSI(15)>=53 AND EMA(3)>EMA(25) AND Mom(10)>=-5', fontsize=15, fontweight='bold', pad=20)
ax1.legend(loc='upper left', fontsize=11)
ax1.grid(True, alpha=0.3)

# 성과지표 텍스트 박스
metrics_text = f'''Strategy Performance:
Total Return: {strategy_total_return:.2f}x
CAGR: {strategy_cagr:.2%}
MDD: {strategy_mdd:.2f}%
Sharpe: {strategy_sharpe:.2f}
Trades: {int(num_trades)}

Benchmark (SMA30):
Total Return: {benchmark_total_return:.2f}x
CAGR: {benchmark_cagr:.2%}
MDD: {benchmark_mdd:.2f}%'''

ax1.text(0.98, 0.97, metrics_text, transform=ax1.transAxes,
         fontsize=9.5, verticalalignment='top', horizontalalignment='right',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.85),
         family='monospace')

# Subplot 2: Drawdown 차트
ax2 = fig.add_subplot(gs[1])
ax2.fill_between(df.index, 0, df['strategy_drawdown'], color='#C1121F', alpha=0.3, label='Strategy DD')
ax2.plot(df.index, df['strategy_drawdown'], color='#C1121F', linewidth=1.5)
ax2.fill_between(df.index, 0, df['benchmark_drawdown'], color='#FCA311', alpha=0.2, label='Benchmark DD')
ax2.plot(df.index, df['benchmark_drawdown'], color='#FCA311', linewidth=1, alpha=0.7)
ax2.set_ylabel('Drawdown (%)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Date', fontsize=11)
ax2.legend(loc='lower left', fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.axhline(y=0, color='black', linewidth=0.8)

# Subplot 3: 월별 수익률 히트맵
ax3 = fig.add_subplot(gs[2])

# NaN 값을 0으로 채우기 (데이터 없는 월)
strategy_monthly_pivot_filled = strategy_monthly_pivot.fillna(0)

sns.heatmap(strategy_monthly_pivot_filled, annot=True, fmt='.1f', cmap='RdYlGn', center=0,
            ax=ax3, cbar_kws={'label': 'Monthly Return (%)'}, linewidths=0.5,
            vmin=-30, vmax=30, annot_kws={'size': 9})
ax3.set_ylabel('Year', fontsize=12, fontweight='bold')
ax3.set_xlabel('Month', fontsize=12, fontweight='bold')
ax3.set_title('Monthly Returns Heatmap (%)', fontsize=13, fontweight='bold', pad=15)

# 저장
plt.tight_layout()
plt.savefig('output/backtest_results.png', dpi=300, bbox_inches='tight')
plt.close()

print("시각화 저장 완료: output/backtest_results.png")

# === CSV 파일 저장 ===
print("CSV 파일 저장 중...")

# 성과 요약 CSV
performance_summary = pd.DataFrame({
    'Metric': ['Total Return', 'CAGR', 'MDD', 'Sharpe Ratio', 'Trades', 'Start Date', 'End Date', 'Days'],
    'Strategy': [
        f"{strategy_total_return:.2f}x",
        f"{strategy_cagr:.2%}",
        f"{strategy_mdd:.2f}%",
        f"{strategy_sharpe:.2f}",
        f"{int(num_trades)}",
        df.index[0].strftime('%Y-%m-%d'),
        df.index[-1].strftime('%Y-%m-%d'),
        total_days
    ],
    'Benchmark (SMA30)': [
        f"{benchmark_total_return:.2f}x",
        f"{benchmark_cagr:.2%}",
        f"{benchmark_mdd:.2f}%",
        f"{benchmark_sharpe:.2f}",
        "-",
        df.index[0].strftime('%Y-%m-%d'),
        df.index[-1].strftime('%Y-%m-%d'),
        total_days
    ],
    'Buy & Hold': [
        f"{buyhold_total_return:.2f}x",
        f"{buyhold_cagr:.2%}",
        "-",
        "-",
        "-",
        df.index[0].strftime('%Y-%m-%d'),
        df.index[-1].strftime('%Y-%m-%d'),
        total_days
    ]
})
performance_summary.to_csv('output/performance_summary.csv', index=False)
print("성과 요약 저장: output/performance_summary.csv")

# 월별 수익률 CSV
strategy_monthly_pivot.to_csv('output/monthly_returns.csv')
print("월별 수익률 저장: output/monthly_returns.csv")

# 거래 로그 (포지션 변경 시점만)
trades = df[df['position_change'] > 0].copy()
trades['action'] = trades['signal'].apply(lambda x: 'BUY' if x == 1 else 'SELL')
trade_log = trades[['close', 'rsi15', 'ema3', 'ema25', 'mom10', 'action', 'strategy_equity']].copy()
trade_log.to_csv('output/trade_log.csv')
print("거래 로그 저장: output/trade_log.csv")

print()
print("="*50)
print("백테스트 완료!")
print("="*50)
print(f"결과 파일:")
print(f"  - output/backtest_results.png")
print(f"  - output/performance_summary.csv")
print(f"  - output/monthly_returns.csv")
print(f"  - output/trade_log.csv")
print()
