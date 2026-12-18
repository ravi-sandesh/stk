import os
import glob
import pandas as pd
import numpy as np
import pandas_ta as ta
import matplotlib.pyplot as plt
from datetime import datetime

# Slippage in premium points per side (0.0 = off). Same convention as the live
# bot's --slippage: buys fill this much above the mark, sells this much below.
SLIPPAGE_POINTS = float(os.environ.get("KITE_SLIPPAGE", "0.0") or 0.0)

# =====================================================================
# 1. REALISTIC ZERODHA KITE FRICTION CALCULATOR
# =====================================================================
def calculate_zerodha_friction(qty_lots, lot_size, entry_premium, exit_premium):
    """
    Calculates exact Zerodha F&O Option transaction charges:
    - Brokerage: Flat Rs. 20 per order (Buy + Sell = Rs. 40 total)
    - STT: 0.125% on Sell Turnover
    - Exchange Txn Charge: 0.05% on Total Turnover (NSE)
    - Stamp Duty: 0.003% on Buy Turnover
    - SEBI charges: 0.0001% on Total Turnover
    - GST: 18% on (Brokerage + Exchange Txn + SEBI)
    """
    qty = qty_lots * lot_size
    buy_turnover = qty * entry_premium
    sell_turnover = qty * exit_premium
    total_turnover = buy_turnover + sell_turnover

    brokerage = 40.0  # Rs 20 Buy + Rs 20 Sell
    stt = sell_turnover * 0.00125
    exchange_txn = total_turnover * 0.0005
    stamp_duty = buy_turnover * 0.00003
    sebi_charges = total_turnover * 0.000001
    gst = 0.18 * (brokerage + exchange_txn + sebi_charges)

    total_friction = brokerage + stt + exchange_txn + stamp_duty + sebi_charges + gst
    return total_friction

# =====================================================================
# 2. ADVANCED PERFORMANCE & METRICS ENGINE
# =====================================================================
def calculate_advanced_metrics(trade_df, initial_capital=100000.0):
    """
    Calculates Max Drawdown (MDD), Profit Factor, Sharpe Ratio, and Expectancy.
    """
    if trade_df.empty:
        return {}

    trade_df = trade_df.copy()
    trade_df['cum_pnl'] = trade_df['net_pnl'].cumsum()
    trade_df['equity'] = initial_capital + trade_df['cum_pnl']
    trade_df['peak'] = trade_df['equity'].cummax()
    trade_df['drawdown'] = trade_df['equity'] - trade_df['peak']
    trade_df['drawdown_pct'] = (trade_df['drawdown'] / trade_df['peak']) * 100

    max_drawdown_rs = trade_df['drawdown'].min()
    max_drawdown_pct = trade_df['drawdown_pct'].min()

    gross_wins = trade_df[trade_df['net_pnl'] > 0]['net_pnl'].sum()
    gross_losses = abs(trade_df[trade_df['net_pnl'] < 0]['net_pnl'].sum())
    profit_factor = gross_wins / gross_losses if gross_losses > 0 else np.inf

    win_count = len(trade_df[trade_df['net_pnl'] > 0])
    loss_count = len(trade_df[trade_df['net_pnl'] < 0])
    total_count = len(trade_df)
    win_rate = (win_count / total_count) * 100 if total_count > 0 else 0

    avg_win = trade_df[trade_df['net_pnl'] > 0]['net_pnl'].mean() if win_count > 0 else 0
    avg_loss = abs(trade_df[trade_df['net_pnl'] < 0]['net_pnl'].mean()) if loss_count > 0 else 0
    payoff_ratio = avg_win / avg_loss if avg_loss > 0 else np.inf

    expectancy = (win_rate / 100 * avg_win) - ((100 - win_rate) / 100 * avg_loss) if total_count > 0 else 0

    returns = trade_df['net_pnl'] / initial_capital
    sharpe_ratio = (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0

    return {
        "max_drawdown_rs": max_drawdown_rs,
        "max_drawdown_pct": max_drawdown_pct,
        "profit_factor": profit_factor,
        "payoff_ratio": payoff_ratio,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
        "sharpe_ratio": sharpe_ratio,
        "gross_wins": gross_wins,
        "gross_losses": gross_losses,
        "win_count": win_count,
        "loss_count": loss_count,
        "total_count": total_count,
    }

# =====================================================================
# 3. EQUITY CURVE & DRAWDOWN VISUALIZER
# =====================================================================
def plot_equity_and_drawdown(trade_df, initial_capital=100000.0, save_path="E:/Ravi/stock/equity_curve.png"):
    """
    Generates and saves a dual-panel Equity Curve & Drawdown chart.
    """
    if trade_df.empty:
        print("No trades to plot.")
        return

    trade_df = trade_df.copy()
    trade_df['equity'] = initial_capital + trade_df['net_pnl'].cumsum()
    trade_df['peak'] = trade_df['equity'].cummax()
    trade_df['drawdown_pct'] = ((trade_df['equity'] - trade_df['peak']) / trade_df['peak']) * 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1]})

    ax1.plot(trade_df['date'], trade_df['equity'], label='Portfolio Equity (Rs.)', color='#1f77b4', linewidth=2)
    ax1.axhline(initial_capital, linestyle='--', color='gray', alpha=0.7, label='Starting Capital')
    ax1.set_title('Mother Candle Options Strategy - 2024 Performance Curve', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Account Equity (Rs.)', fontsize=12)
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='upper left')

    ax2.fill_between(trade_df['date'], trade_df['drawdown_pct'], 0, color='#d62728', alpha=0.4, label='Drawdown %')
    ax2.set_ylabel('Drawdown %', fontsize=12)
    ax2.set_xlabel('Trade Date', fontsize=12)
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='lower left')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Equity chart successfully saved to: {save_path}")
    plt.close()

# ==========================================
# TIER 2: THE OPTIONS DATA ENGINE
# ==========================================
class OptionsDataEngine:
    def __init__(self, root_directory):
        self.root_dir = root_directory
        self.file_index = self._build_file_index()
        
    def _build_file_index(self):
        """Scans the Kaggle folders once and maps trade dates to their exact CSV path."""
        print("Indexing options data files...")
        index = {}
        # Adjust the search pattern to match your folder structure (e.g., "2024*/*.csv")
        search_pattern = os.path.join(self.root_dir, "2024*", "**", "*.csv")
        all_files = glob.glob(search_pattern, recursive=True)
        
        for filepath in all_files:
            filename = os.path.basename(filepath)
            if not filename.startswith("NIFTY-") or filename == "expiry.csv":
                continue
            try:
                # Extract '01JAN24' from NIFTY-01FEB24-01JAN24.csv
                trade_date_str = filename.split('-')[2].replace('.csv', '')
                trade_date = datetime.strptime(trade_date_str, "%d%b%y").date()
                index[trade_date] = filepath
            except Exception:
                pass
                
        print(f"Successfully indexed {len(index)} daily option files.")
        return index

    def get_option_premium(self, trade_datetime, target_strike, option_type):
        """Fetches the 1-min option data from the exact trigger time onwards."""
        trade_date = trade_datetime.date()
        target_time_str = trade_datetime.strftime("%H:%M")
        
        filepath = self.file_index.get(trade_date)
        if not filepath:
            return None, None
            
        df = pd.read_csv(filepath)
        
        # Filter for the exact contract
        contract_df = df[(df['strike_price'] == target_strike) & (df['right'] == option_type)]
        
        # Slice the dataframe from the entry minute to the end of the day
        future_data = contract_df[contract_df['datetime'] >= target_time_str]
        
        if future_data.empty:
            return None, None
            
        entry_premium = future_data.iloc[0]['close']
        return entry_premium, future_data

# ==========================================
# TIER 1: THE SPOT ENGINE & P&L LOOP
# ==========================================
def run_integrated_backtest(options_folder_path, spot_csv_path):
    print(f"Loading historical 15-minute Nifty 50 Spot data from:\n{spot_csv_path}")
    
    # Load local CSV instead of Yahoo Finance
    df = pd.read_csv(spot_csv_path)
    
    # Standardize column names (open, high, low, close)
    df.columns = [c.lower().strip() for c in df.columns]
    
    # Locate the date/time column dynamically based on Kaggle schema
    time_col = [c for c in df.columns if 'date' in c or 'time' in c][0]
    df['datetime'] = pd.to_datetime(df[time_col])
    df.set_index('datetime', inplace=True)
    df.sort_index(inplace=True)
    
    # Filter strictly for 2024 to align with your options data
    start_date = '2024-01-01'
    end_date = '2024-12-31'
    df = df.loc[start_date:end_date].copy()
    
    if df.empty:
        print(f"ERROR: No spot data found between {start_date} and {end_date}.")
        return

    print(f"Loaded {len(df)} Spot 15m candles for 2024. Calculating indicators...")
    
    # 1. Pre-Calculate Spot Indicators (Rules 3, 4, 7)
    df['body'] = abs(df['close'] - df['open'])
    df['length'] = df['high'] - df['low']
    df['avg_body_8'] = df['body'].rolling(window=8).mean().shift(1)
    df['is_mc'] = (df['body'] >= (1.5 * df['avg_body_8'])) & (df['body'] >= (0.7 * df['length']))
    
    df['mc_high'] = np.where(df['is_mc'], df['high'], np.nan)
    df['mc_low'] = np.where(df['is_mc'], df['low'], np.nan)
    df['active_mc_high'] = df['mc_high'].ffill(limit=50)
    df['active_mc_low'] = df['mc_low'].ffill(limit=50)
    
    df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['trend'] = np.where(df['close'] > df['ema_50'], 'UP', 'DOWN')
    
    # Rule 7 Indicator (Heavy Trend Detection)
    df.ta.adx(length=14, append=True) # Adds column 'ADX_14'

    # 2. Account & State Machine Setup (Rule 1 & 7)
    initial_capital = 100000.0
    current_capital = initial_capital
    max_risk_per_trade = 1500.0
    lot_size = 25
    
    # State Machine Variables
    execution_mode = 'LIVE'
    paper_win_count = 0
    active_heavy_trend = False
    
    results = {'Wins': 0, 'Losses': 0, 'Total_Fees_Paid': 0.0, 'Total_Slippage': 0.0}
    trade_log = []
    trade_records = []
    
    options_db = OptionsDataEngine(options_folder_path)
    skip_until_time = None 

    print("\nStarting the Options P&L Simulation...")
    
    for i in range(1, len(df)):
        current = df.iloc[i]
        prev = df.iloc[i-1]
        timestamp = df.index[i]
        
        if timestamp.hour == 9 and timestamp.minute <= 15:
            continue
            
        if skip_until_time and timestamp < skip_until_time:
            continue
        else:
            skip_until_time = None

        # --- RULE 7: TREND STATE MONITOR ---
        if pd.notna(current.get('ADX_14')):
            current_adx = current['ADX_14']
            if current_adx > 35 and not active_heavy_trend:
                active_heavy_trend = True
                execution_mode = 'PAPER'
                paper_win_count = 0
                trade_log.append(f"[{timestamp.date()}] SYSTEM: Heavy Trend Detected (ADX > 35). Switching to PAPER Mode.")
            elif current_adx < 25 and active_heavy_trend:
                active_heavy_trend = False
                execution_mode = 'LIVE'
                paper_win_count = 0
                trade_log.append(f"[{timestamp.date()}] SYSTEM: Heavy Trend Ended. Returning to LIVE Mode.")

        # --- DETECT BREAKOUT ON SPOT ---
        signal = None
        option_type = None
        if (current['close'] > current['active_mc_high']) and (prev['close'] <= prev['active_mc_high']) and (current['trend'] == 'UP'):
            signal = 'LONG'
            option_type = 'CE'
        elif (current['close'] < current['active_mc_low']) and (prev['close'] >= prev['active_mc_low']) and (current['trend'] == 'DOWN'):
            signal = 'SHORT'
            option_type = 'PE'

        # --- EXECUTE THE OPTIONS HANDOFF ---
        if signal:
            spot_price = current['close']
            atm_strike = round(spot_price / 50) * 50
            
            entry_premium, premium_chart = options_db.get_option_premium(timestamp, atm_strike, option_type)
            if entry_premium is None:
                continue

            # A market buy fills above the mark; every level below is built
            # from the real fill, not from the quoted premium.
            entry_premium = entry_premium + SLIPPAGE_POINTS
                
            # Rule 6: 1:2 Risk/Reward on Premium
            premium_risk = entry_premium * 0.20 
            premium_target_points = entry_premium * 0.40 
            
            target_price = entry_premium + premium_target_points
            sl_price = entry_premium - premium_risk
            
            rupee_risk_per_lot = premium_risk * lot_size
            if rupee_risk_per_lot <= 0:
                continue
            qty_lots = int(max_risk_per_trade // rupee_risk_per_lot)
            
            if qty_lots < 1:
                continue 
                
            # --- RULE 8 INTEGRATED: 1-MINUTE PREMIUM LOOP ---
            exit_hit = False
            scaled = False
            q1_lots = qty_lots
            q2_lots = 0
            
            p0 = entry_premium
            r_points = p0 * 0.20  # 20% Risk (1R)
            
            scale_trigger_price = p0 + r_points  # 1:1 Profit Level (+20%)
            target_price = p0 + (2 * r_points)   # 1:2 Target Level (+40%)
            current_sl_price = p0 - r_points     # Initial SL (-20%)
            
            scale_entry_price = 0.0
            exit_premium = 0.0
            trade_pnl = 0.0
            outcome = ""
            
            for _, min_row in premium_chart.iterrows():
                high_p = min_row['high']
                low_p = min_row['low']
                
                # --- RULE 8: CHECK SCALING TRIGGER (1:1 PROFIT REACHED) ---
                if not scaled and high_p >= scale_trigger_price:
                    scaled = True
                    q2_lots = q1_lots  # Add equal size (1:1 scale)
                    # The add fills at the ask, above the trigger mark.
                    scale_entry_price = scale_trigger_price + SLIPPAGE_POINTS
                    # Combined stop = lot-weighted breakeven of both fills
                    # (matches the live bot's rule 8 after commit a085b93).
                    current_sl_price = ((q1_lots * p0 + q2_lots * scale_entry_price)
                                        / (q1_lots + q2_lots)) if (q1_lots + q2_lots) > 0 else p0

                # --- CHECK STOP-LOSS (PESSIMISTIC CHECK FIRST) ---
                if low_p <= current_sl_price:
                    # The stop is a market sell: it fills below the trigger.
                    exit_premium = max(0.01, current_sl_price - SLIPPAGE_POINTS)
                    if not scaled:
                        trade_pnl = (exit_premium - p0) * (q1_lots * lot_size)
                        outcome = "LOSS"
                    else:
                        pnl_leg1 = (exit_premium - p0) * (q1_lots * lot_size)
                        pnl_leg2 = (exit_premium - scale_entry_price) * (q2_lots * lot_size)
                        trade_pnl = pnl_leg1 + pnl_leg2
                        outcome = "SCALED_SL"

                    exit_hit = True

                # --- CHECK TARGET ---
                elif high_p >= target_price:
                    exit_premium = max(0.01, target_price - SLIPPAGE_POINTS)
                    if not scaled:
                        trade_pnl = (exit_premium - p0) * (q1_lots * lot_size)
                        outcome = "WIN"
                    else:
                        pnl_leg1 = (exit_premium - p0) * (q1_lots * lot_size)  # +2R
                        pnl_leg2 = (exit_premium - scale_entry_price) * (q2_lots * lot_size)  # +1R
                        trade_pnl = pnl_leg1 + pnl_leg2
                        outcome = "SCALED_WIN"  # Total +3R win

                    exit_hit = True
                    
                if exit_hit:
                    # Sync Spot clock forward to option exit time
                    exit_time_str = min_row['datetime']
                    skip_until_time = datetime.strptime(f"{timestamp.date()} {exit_time_str}", "%Y-%m-%d %H:%M")
                    skip_until_time = pd.Timestamp(skip_until_time).tz_localize(timestamp.tz)
                    break
                    
            if exit_hit:
                total_lots = q1_lots + q2_lots
                
                # --- APPLY P&L BASED ON RULE 7 ADX STATE MACHINE ---
                if execution_mode == 'PAPER':
                    if 'WIN' in outcome:
                        paper_win_count += 1
                        log_tag = "[PAPER SCALED WIN]" if scaled else "[PAPER WIN]"
                        trade_log.append(f"{timestamp.date()} | {log_tag} | {atm_strike} {option_type} | Unlocking Live Mode...")
                        if paper_win_count >= 1:
                            execution_mode = 'LIVE'
                    else:
                        log_tag = "[PAPER SCALED LOSS]" if scaled else "[PAPER LOSS]"
                        trade_log.append(f"{timestamp.date()} | {log_tag} | {atm_strike} {option_type} | Staying in Paper Mode.")
                        
                elif execution_mode == 'LIVE':
                    is_win = 'WIN' in outcome
                    results['Wins'] += (1 if is_win else 0)
                    results['Losses'] += (0 if is_win else 1)
                    
                    # --- REALISTIC ZERODHA FRICTION ---
                    total_fees = calculate_zerodha_friction(total_lots, lot_size, p0, exit_premium)
                    net_pnl = trade_pnl - total_fees
                    current_capital += net_pnl
                    results['Total_Fees_Paid'] += total_fees
                    trade_slippage = SLIPPAGE_POINTS * 2 * total_lots * lot_size
                    results['Total_Slippage'] += trade_slippage

                    # Record trade for metrics & plotting
                    trade_records.append({
                        'date': timestamp.date(),
                        'outcome': outcome,
                        'strike': atm_strike,
                        'option_type': option_type,
                        'qty_lots': total_lots,
                        'entry_premium': p0,
                        'exit_premium': exit_premium,
                        'gross_pnl': trade_pnl,
                        'fees': total_fees,
                        'net_pnl': net_pnl,
                        'balance': current_capital,
                        'scaled': scaled,
                        'slippage': trade_slippage,
                    })
                    
                    scale_str = f"(Scaled {total_lots} lots)" if scaled else f"({q1_lots} lots)"
                    trade_log.append(f"{timestamp.date()} | {outcome:10s} | {atm_strike} {option_type} {scale_str} | Entry: Rs.{p0:.2f} | Exit: Rs.{exit_premium:.2f} | Net P&L: Rs.{net_pnl:,.2f} | Bal: Rs.{current_capital:,.2f}")

    # --- BUILD TRADE DATAFRAME ---
    trade_df = pd.DataFrame(trade_records)
    
    # Export all trades to CSV for detailed analysis
    trade_df.to_csv("E:/Ravi/stock/all_trades_2024.csv", index=False)
    
    # --- PRINT FINAL REPORT ---
    print("\n" + "="*60)
    print("OPTIONS PREMIUM BACKTEST RESULTS (WITH RULE 7)")
    print("="*60)
    for log in trade_log: 
        print(log)
        
    total_trades = results['Wins'] + results['Losses']
    win_rate = (results['Wins'] / total_trades) * 100 if total_trades > 0 else 0
    net_profit = current_capital - initial_capital
    
    print("-" * 60)
    print(f"Total LIVE Trades: {total_trades} (Wins: {results['Wins']} | Losses: {results['Losses']})")
    print(f"Live Win Rate: {win_rate:.2f}%")
    print(f"Total Fees Paid (Zerodha): Rs.{results['Total_Fees_Paid']:,.2f}")
    print(f"Total Slippage Paid: Rs.{results['Total_Slippage']:,.2f} "
          f"({SLIPPAGE_POINTS:.2f} pts/side)")
    print(f"Starting Capital: Rs.{initial_capital:,.2f}")
    print(f"Ending Capital: Rs.{current_capital:,.2f}")
    print(f"Net Profit (After Fees): Rs.{net_profit:,.2f}")
    print("="*60)
    
    # --- ADVANCED PERFORMANCE METRICS ---
    if not trade_df.empty:
        metrics = calculate_advanced_metrics(trade_df, initial_capital)
        
        print("\n" + "="*60)
        print("INSTITUTIONAL PERFORMANCE METRICS")
        print("="*60)
        print(f"Max Drawdown (Rs):   Rs.{metrics['max_drawdown_rs']:>12,.2f}")
        print(f"Max Drawdown (%):      {metrics['max_drawdown_pct']:>10.2f}%")
        print(f"Profit Factor:         {metrics['profit_factor']:>10.2f}")
        print(f"Payoff Ratio:          {metrics['payoff_ratio']:>10.2f}")
        print(f"Win Rate:              {metrics['win_rate']:>10.2f}%")
        print(f"Expectancy per trade:  Rs.{metrics['expectancy']:>10,.2f}")
        print(f"Sharpe Ratio:          {metrics['sharpe_ratio']:>10.2f}")
        print(f"Gross Wins:            Rs.{metrics['gross_wins']:>12,.2f}")
        print(f"Gross Losses:          Rs.{metrics['gross_losses']:>12,.2f}")
        print(f"Avg Win:               Rs.{metrics['avg_win']:>12,.2f}")
        print(f"Avg Loss:              Rs.{metrics['avg_loss']:>12,.2f}")
        print("="*60)
        
        # --- EQUITY CURVE & DRAWDOWN CHART ---
        plot_equity_and_drawdown(trade_df, initial_capital, save_path="E:/Ravi/stock/equity_curve.png")

if __name__ == "__main__":
    LOCAL_KAGGLE_DATA_PATH = "E:/Ravi/stock"
    LOCAL_SPOT_CSV_PATH = "E:/Ravi/stock/NSE_Nifty_50_Index_Minute_data/NIFTY 50_15minute.csv"
    
    run_integrated_backtest(LOCAL_KAGGLE_DATA_PATH, LOCAL_SPOT_CSV_PATH)