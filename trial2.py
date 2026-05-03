from AlgorithmImports import *
from hmmlearn import hmm
import numpy as np
from scipy.integrate import quad
import warnings

# ====================== HESTON (unchanged) ======================

def heston_char_func(u, T, v0, theta, kappa, xi, rho, r):
    d = np.sqrt((rho * xi * u * 1j - kappa)**2 + xi**2 * (u**2 + u * 1j))
    g = (kappa - rho * xi * u * 1j - d) / (kappa - rho * xi * u * 1j + d)
    C = (r * u * 1j * T + (kappa * theta / xi**2) * ((kappa - rho * xi *
         u * 1j - d) * T - 2 * np.log((1 - g * np.exp(-d * T)) / (1 - g))))
    D = ((kappa - rho * xi * u * 1j - d) / xi**2) * \
        ((1 - np.exp(-d * T)) / (1 - g * np.exp(-d * T)))
    return np.exp(C + D * v0)


def heston_call_price(S, K, T, r, v0, theta, kappa, xi, rho, limit=200):
    def integrand1(u): return np.real(np.exp(-1j * u * np.log(K)) *
                                      heston_char_func(u, T, v0, theta, kappa, xi, rho, r) / (1j * u))
    def integrand2(u): return np.real(np.exp(-1j * u * np.log(K)) *
                                      heston_char_func(u - 1j, T, v0, theta, kappa, xi, rho, r) / (1j * u))
    P1 = 0.5 + (1 / np.pi) * quad(integrand1, 0, limit)[0]
    P2 = 0.5 + (1 / np.pi) * quad(integrand2, 0, limit)[0]
    return S * P1 - K * np.exp(-r * T) * P2


class RegimeAwareMultiFactorAlgorithm(QCAlgorithm):
    def Initialize(self):
        self.SetStartDate(2015, 1, 1)
        self.SetCash(100000)
        # or InteractiveBrokers
        self.SetBrokerageModel(BrokerageName.ALPACA, AccountType.CASH)
        self.SetSecurityInitializer(self.CustomSecurityInitializer)
        # For daily data, avoid submitting orders at invalid MOO conversion times.
        self.Settings.DailyPreciseEndTime = False
        self.SetWarmUp(420, Resolution.Daily)

        self.symbol = self.AddEquity("SPY", Resolution.Daily).Symbol
        self.symbol_data = RollingWindow[TradeBar](2)

        # === Indicators ===
        self.fast_ma = self.SMA(self.symbol, 10, Resolution.Daily)
        self.slow_ma = self.SMA(self.symbol, 30, Resolution.Daily)
        self.rsi = self.RSI(self.symbol, 14, MovingAverageType.Wilders, Resolution.Daily)
        self.macd = self.MACD(self.symbol, 12, 26, 9, MovingAverageType.Exponential, Resolution.Daily)
        self.atr = self.ATR(self.symbol, 14, MovingAverageType.Simple, Resolution.Daily)
        self.bbands = self.BB(self.symbol, 20, 2, MovingAverageType.Simple, Resolution.Daily)

        self.returns = RollingWindow[float](90)
        self.vol = self.STD(self.symbol, 60, Resolution.Daily)  # approx
        # will convert to returns later
        self.momentum = self.SMA(self.symbol, 90, Resolution.Daily)

        self.use_ff_factors = False
        self.use_heston_signal = False
        self.ff_data = None
        if self.use_ff_factors:
            self.ff_data = self.AddData(
                FamaFrenchFactors, "FF", Resolution.Daily).Symbol

        # HMM setup
        self.hmm_components = 2
        self.hmm_train_window = 320
        self.hmm_retrain_freq = 80
        self.hmm_n_iter = 300
        self.features_buffer = []
        self.hmm_model = None
        self.last_means = None
        self.last_stds = None
        self.regime = 0  # 0=Range, 1=Bull, 2=Bear
        self.regime_prob = 0.0
        self.bar_counter = 0
        self.bull_state = None
        self.bear_state = None

        self.entry_price = None
        self.peak_price = None
        self.bars_in_position = 0
        self.trades = 0
        self.last_entry_bar = -10_000

        self.heston_params = {
            0: {"v0": 0.04, "theta": 0.04, "kappa": 2.5, "xi": 0.3, "rho": -0.6},
            1: {"v0": 0.03, "theta": 0.035, "kappa": 1.8, "xi": 0.25, "rho": -0.7},
            2: {"v0": 0.06, "theta": 0.055, "kappa": 3.0, "xi": 0.45, "rho": -0.5}
        }

        self.params = {  # For optimization
            'position_size_base': 0.70, 'bull_size_mult': 1.20, 'bear_size_mult': 0.20,
            'range_size_mult': 0.45, 'stop_loss': 0.055, 'trailing_atr_mult': 3.2,
            'trend_score_threshold': 0.50, 'range_score_threshold': 0.40,
            'min_regime_prob': 0.55, 'max_hold_bars': 160, 'min_hold_bars': 12,
            'min_bars_between_entries': 6
        }
        self.max_target_exposure = 0.95

    def OnData(self, data: Slice):
        if not data.ContainsKey(self.symbol) or not self.fast_ma.IsReady or self.IsWarmingUp:
            return

        if self.symbol not in data.Bars:
            return
        bar = data.Bars[self.symbol]
        if bar is None:
            return

        self.symbol_data.Add(bar)
        price = bar.Close
        if self.symbol_data.Count < 2:
            return

        prev_price = self.symbol_data[1].Close
        ret = (price / prev_price - 1.0) if prev_price > 0 else 0.0
        self.returns.Add(float(ret))
        self.bar_counter += 1

        # Feature vector (expand as needed)
        feat = np.array([
            ret,
            float(self.vol.Current.Value) if self.vol.IsReady else 0,
            float(self.macd.Current.Value -
                  self.macd.Signal.Current.Value) if self.macd.IsReady else 0,
            float(self.rsi.Current.Value) if self.rsi.IsReady else 50,
            # adjust
            float(self.momentum.Current.Value) if self.momentum.IsReady else 0,
            0.0,  # ff_market placeholder
            0.0,  # ff_smb placeholder
            0.0,  # ff_hml placeholder
            0.0,  # ff_rmw placeholder
            0.0,  # ff_cma placeholder
            0.0,  # ff_mom placeholder
        ]).reshape(1, -1)

        self.features_buffer.append(feat[0])

        # Retrain HMM periodically
        if len(self.features_buffer) > self.hmm_train_window and self.bar_counter % self.hmm_retrain_freq == 0:
            self._train_hmm()

        if self.hmm_model is not None:
            self._update_regime()

        # === Trading Logic (mirrors your next()) ===
        pos = self.Portfolio[self.symbol].Quantity

        # Trailing / Time / Fixed stops
        if pos > 0:
            self.bars_in_position += 1
            self.peak_price = max(self.peak_price or price, price)
            trailing_stop = self.peak_price - \
                self.params['trailing_atr_mult'] * \
                float(self.atr.Current.Value)
            if price < trailing_stop or price < self.entry_price * (1 - self.params['stop_loss']) or self.bars_in_position >= self.params['max_hold_bars']:
                self.Liquidate(self.symbol)
                self.Log(f"Exit triggered: Trailing/Fixed/Time")
                return

        if self.Portfolio.Invested:
            return  # or add more rules

        if (self.bar_counter - self.last_entry_bar) < self.params['min_bars_between_entries']:
            return

        factor_score = self._compute_factor_score()

        if self.use_heston_signal:
            heston_params = self.heston_params.get(
                self.regime, self.heston_params[0])
            _ = heston_call_price(price, price, 0.25, 0.04, **heston_params)

        # Bull
        if self.regime == 1 and self.regime_prob >= self.params['min_regime_prob']:
            if self.fast_ma.Current.Value > self.slow_ma.Current.Value and factor_score > self.params['trend_score_threshold']:
                target = min(self.max_target_exposure, self.params['position_size_base'] * self.params['bull_size_mult'])
                size = self.CalculateOrderQuantity(self.symbol, target)
                if size > 0:
                    self.MarketOrder(self.symbol, size)
                    self.entry_price = price
                    self.peak_price = price
                    self.last_entry_bar = self.bar_counter

        elif self.regime == 2 and self.regime_prob >= self.params['min_regime_prob']:  # Bear - exit only in this port
            if pos > 0:
                self.Liquidate(self.symbol)

        else:
            # In 2-state mode, treat non-bull/non-bear-confidence periods as no-trade.
            pass

    def _train_hmm(self):
        X = np.array(self.features_buffer[-self.hmm_train_window:], dtype=float)
        X = X[~np.isnan(X).any(axis=1)]
        if len(X) < max(150, self.hmm_components * 30):
            return

        means = X.mean(axis=0)
        stds = X.std(axis=0)
        stds[stds < 1e-8] = 1.0
        X_scaled = (X - means) / stds
        if np.unique(np.round(X_scaled, 6), axis=0).shape[0] < self.hmm_components:
            return

        model = hmm.GaussianHMM(
            n_components=self.hmm_components,
            covariance_type="diag",
            n_iter=self.hmm_n_iter,
            random_state=42
        )
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=RuntimeWarning)
                warnings.filterwarnings("ignore", message="Model is not converging.*")
                model.fit(X_scaled)
            # Validate fitted parameters to avoid nan startprob_/transmat crashes at predict time.
            if (
                not np.all(np.isfinite(model.startprob_))
                or not np.all(np.isfinite(model.transmat_))
                or not np.all(np.isfinite(model.means_))
                or not np.all(np.isfinite(model.covars_))
            ):
                self.Debug("HMM train skipped: non-finite fitted parameters")
                return
            if abs(float(np.sum(model.startprob_)) - 1.0) > 1e-6:
                self.Debug("HMM train skipped: startprob does not sum to 1")
                return
            row_sums = np.sum(model.transmat_, axis=1)
            if np.any(np.abs(row_sums - 1.0) > 1e-6):
                self.Debug("HMM train skipped: transmat rows do not sum to 1")
                return

            # Map raw HMM states to semantic bull/bear by average return of each state.
            hidden_states = model.predict(X_scaled)
            state_means = []
            for s in range(self.hmm_components):
                state_rets = X[hidden_states == s, 0]
                mean_ret = float(np.mean(state_rets)) if len(state_rets) > 0 else -1e9
                state_means.append(mean_ret)
            self.bull_state = int(np.argmax(state_means))
            self.bear_state = int(np.argmin(state_means))

            self.hmm_model = model
            self.last_means = means
            self.last_stds = stds
        except Exception as e:
            self.Debug(f"HMM train skipped: {e}")

    def _update_regime(self):
        if self.hmm_model is None or self.last_means is None or self.last_stds is None:
            return
        recent = np.array(self.features_buffer[-self.hmm_train_window:], dtype=float)
        recent = recent[~np.isnan(recent).any(axis=1)]
        if len(recent) < 30:
            return
        recent_scaled = (recent - self.last_means) / self.last_stds
        recent_scaled = np.nan_to_num(recent_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        try:
            states = self.hmm_model.predict(recent_scaled)
            probs = self.hmm_model.predict_proba(recent_scaled)
            raw_state = int(states[-1])
            raw_prob = float(probs[-1][raw_state])

            if self.bull_state is not None and raw_state == self.bull_state:
                self.regime = 1
            elif self.bear_state is not None and raw_state == self.bear_state:
                self.regime = 2
            else:
                self.regime = 0
            self.regime_prob = raw_prob
        except Exception as e:
            self.Debug(f"HMM predict skipped: {e}")
            # Fail safe for live/paper stability: keep trading with neutral regime.
            self.hmm_model = None
            self.regime = 0
            self.regime_prob = 0.0

    def _compute_factor_score(self):
        mom = np.tanh(float(self.momentum.Current.Value) / 100.0) if self.momentum.IsReady else 0.0
        vol_score = -np.tanh(float(self.vol.Current.Value) * 10.0) if self.vol.IsReady else 0.0
        tech = 1.0 if self.fast_ma.Current.Value > self.slow_ma.Current.Value else -1.0
        rsi_val = float(self.rsi.Current.Value) if self.rsi.IsReady else 50.0
        rsi_score = (50.0 - rsi_val) / 50.0
        macd_score = 0.0
        if self.macd.IsReady:
            macd_score = float(np.sign(self.macd.Current.Value - self.macd.Signal.Current.Value))

        if self.regime == 1:
            weights = [0.30, 0.15, 0.25, 0.10, 0.20]
        elif self.regime == 2:
            weights = [0.15, 0.35, 0.20, 0.15, 0.15]
        else:
            weights = [0.20, 0.20, 0.15, 0.25, 0.20]

        score = (weights[0] * mom + weights[1] * vol_score + weights[2] * tech +
                 weights[3] * rsi_score + weights[4] * macd_score)
        return (score + 2.0) / 4.0

    def CustomSecurityInitializer(self, security: Security) -> None:
        security.SetDataNormalizationMode(DataNormalizationMode.Adjusted)
        security.SetLeverage(1.0)

# Custom Data for Fama-French


class FamaFrenchFactors(PythonData):
    def GetSource(self, config, date, isLiveMode):
        return SubscriptionDataSource("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip", SubscriptionTransportMedium.RemoteFile, FileFormat.Csv)
    # Parser logic intentionally omitted in this template.

# Deploy this in QuantConnect, run backtest first, then paper.
