"""
Monte Carlo Simulation — Vulcan Materials (VMC) Stock Price
Uses Geometric Brownian Motion to simulate future price paths.
"""

import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from datetime import datetime, timedelta


# --- Configuration ---
TICKER = "VMC"
HISTORY_YEARS = 3       # Years of historical data to estimate parameters
FORECAST_DAYS = 252     # Trading days to forecast (1 year)
NUM_SIMULATIONS = 1000  # Number of price paths to simulate
CONFIDENCE = [5, 25, 50, 75, 95]  # Percentiles to highlight


def fetch_data(ticker: str, years: int) -> np.ndarray:
    """Download historical closing prices and return daily log returns."""
    end = datetime.today()
    start = end - timedelta(days=years * 365)
    df = yf.download(ticker, start=start, end=end, progress=False)
    prices = df["Close"].squeeze()
    log_returns = np.log(prices / prices.shift(1)).dropna()
    print(f"\nFetched {len(prices)} trading days of {ticker} data.")
    print(f"Latest close:  ${prices.iloc[-1]:.2f}")
    return prices.iloc[-1], log_returns.values


def estimate_parameters(log_returns: np.ndarray, trading_days: int = 252):
    """Estimate annualised drift (mu) and volatility (sigma)."""
    daily_mean = np.mean(log_returns)
    daily_std = np.std(log_returns)
    mu = daily_mean * trading_days
    sigma = daily_std * np.sqrt(trading_days)
    print(f"\nEstimated parameters (annualised):")
    print(f"  Drift (mu):      {mu:.2%}")
    print(f"  Volatility (sigma): {sigma:.2%}")
    return daily_mean, daily_std


def run_simulation(
    S0: float,
    daily_mean: float,
    daily_std: float,
    days: int,
    n_sims: int,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulate price paths using Geometric Brownian Motion.
    Returns array of shape (days + 1, n_sims).
    """
    rng = np.random.default_rng(seed)
    dt = 1  # 1 trading day
    # GBM: S_t = S_{t-1} * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    drift = (daily_mean - 0.5 * daily_std**2) * dt
    shock = daily_std * np.sqrt(dt)

    Z = rng.standard_normal((days, n_sims))
    daily_returns = np.exp(drift + shock * Z)

    paths = np.empty((days + 1, n_sims))
    paths[0] = S0
    for t in range(1, days + 1):
        paths[t] = paths[t - 1] * daily_returns[t - 1]

    return paths


def print_summary(S0: float, paths: np.ndarray, risk_free_rate: float = 0.05):
    """Print key statistics for the final simulated prices."""
    final_prices = paths[-1]
    daily_returns = np.diff(paths, axis=0) / paths[:-1]
    mean_daily_return = np.mean(daily_returns)
    std_daily_return = np.std(daily_returns)
    sharpe = (mean_daily_return * 252 - risk_free_rate) / (std_daily_return * np.sqrt(252))

    print(f"\n--- Simulation Results ({paths.shape[1]:,} paths, {paths.shape[0]-1} days) ---")
    print(f"  Starting price:   ${S0:.2f}")
    print(f"  Mean outcome:     ${np.mean(final_prices):.2f}")
    print(f"  Median outcome:   ${np.median(final_prices):.2f}")
    for p in [5, 25, 75, 95]:
        label = f"  {p}th percentile:"
        print(f"{label:22} ${np.percentile(final_prices, p):.2f}")
    prob_gain = np.mean(final_prices > S0) * 100
    print(f"\n  Probability of gain: {prob_gain:.1f}%")
    print(f"  Sharpe ratio:        {sharpe:.2f}  (risk-free rate: {risk_free_rate:.0%}")


def plot_results(S0: float, paths: np.ndarray, ticker: str, forecast_days: int):
    """Plot simulated price paths and final price distribution."""
    days = np.arange(paths.shape[0])
    final_prices = paths[-1]
    percentile_values = {p: np.percentile(paths, p, axis=1) for p in CONFIDENCE}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"{ticker} Monte Carlo Simulation — {forecast_days}-Day Forecast\n"
        f"({paths.shape[1]:,} simulated paths)",
        fontsize=13,
        fontweight="bold",
    )

    # --- Left: price paths ---
    sample_paths = min(200, paths.shape[1])
    ax1.plot(days, paths[:, :sample_paths], alpha=0.05, color="steelblue", linewidth=0.8)

    colors = ["#d62728", "#ff7f0e", "#2ca02c", "#ff7f0e", "#d62728"]
    labels = ["5th", "25th", "50th (median)", "75th", "95th"]
    for p, color, label in zip(CONFIDENCE, colors, labels):
        ax1.plot(days, percentile_values[p], color=color, linewidth=1.8, label=label)

    ax1.axhline(S0, color="black", linestyle="--", linewidth=1, label="Start price")
    ax1.set_xlabel("Trading Days")
    ax1.set_ylabel("Price (USD)")
    ax1.set_title("Simulated Price Paths")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # --- Right: final price distribution ---
    ax2.hist(final_prices, bins=80, color="steelblue", edgecolor="white", linewidth=0.3)
    ax2.axvline(S0, color="black", linestyle="--", linewidth=1.5, label=f"Start: ${S0:.0f}")
    ax2.axvline(np.median(final_prices), color="#2ca02c", linewidth=1.5,
                label=f"Median: ${np.median(final_prices):.0f}")
    ax2.axvline(np.percentile(final_prices, 5), color="#d62728", linewidth=1.5,
                linestyle=":", label=f"5th pct: ${np.percentile(final_prices, 5):.0f}")
    ax2.axvline(np.percentile(final_prices, 95), color="#d62728", linewidth=1.5,
                linestyle=":", label=f"95th pct: ${np.percentile(final_prices, 95):.0f}")
    ax2.set_xlabel("Final Price (USD)")
    ax2.set_ylabel("Frequency")
    ax2.set_title(f"Distribution of Prices at Day {forecast_days}")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("vmc_monte_carlo.png", dpi=150, bbox_inches="tight")
    print("\nChart saved to vmc_monte_carlo.png")
    plt.show()


def main():
    S0, log_returns = fetch_data(TICKER, HISTORY_YEARS)
    daily_mean, daily_std = estimate_parameters(log_returns)
    paths = run_simulation(S0, daily_mean, daily_std, FORECAST_DAYS, NUM_SIMULATIONS)
    print_summary(S0, paths)
    plot_results(S0, paths, TICKER, FORECAST_DAYS)


if __name__ == "__main__":
    main()
