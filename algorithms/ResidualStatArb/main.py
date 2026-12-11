"""Backtest adapter. Assemble with python run.py lean-project --out <project>."""
import json
from datetime import date, timedelta

import numpy as np
from AlgorithmImports import (AccountType, BrokerageName, CashAmount, ConstantRiskFreeRateInterestRateModel,
                              ConstantSlippageModel,
                              DataNormalizationMode, FeeModel, OrderFee, OrderStatus,
                              QCAlgorithm, Resolution)
from strategy import Config, WalkForward, limit_cash_purchases


class NotionalFee(FeeModel):
    def __init__(self, bps):
        self.rate = bps / 10_000

    def get_order_fee(self, parameters):
        charged = abs(float(parameters.order.quantity)) * float(parameters.security.price) * self.rate
        return OrderFee(CashAmount(charged, "USD"))


class ResidualStatArb(QCAlgorithm):
    def initialize(self):
        if self.live_mode:
            raise ValueError("This project is for backtests only")
        cfg = Config.from_dict(json.loads(self.get_parameter("settings") or "{}"))
        self._cfg = cfg
        mode = self.get_parameter("strategy") or "factor"
        start = date.fromisoformat(self.get_parameter("start") or "2015-01-01")
        self._last = date.fromisoformat(self.get_parameter("end") or "2024-12-31")
        self.set_start_date(start.year, start.month, start.day)
        self.set_end_date(self._last.year, self._last.month, self._last.day)
        self.set_cash(cfg.initial_cash)
        self.set_risk_free_interest_rate_model(ConstantRiskFreeRateInterestRateModel(0))
        self.set_brokerage_model(BrokerageName.QUANTCONNECT_BROKERAGE,
                                 AccountType.CASH if cfg.long_only else AccountType.MARGIN)
        self.settings.daily_precise_end_time = True
        self._model = WalkForward(mode, cfg)
        self._assets = []
        for ticker in self._model.symbols:
            asset = self.add_equity(ticker, Resolution.DAILY, fill_forward=False,
                                    data_normalization_mode=DataNormalizationMode.ADJUSTED)
            asset.set_fee_model(NotionalFee(cfg.fee_bps))
            asset.set_slippage_model(ConstantSlippageModel(cfg.slippage_bps / 10_000))
            self._assets.append(asset)
        self.set_benchmark(cfg.benchmark)
        self._previous_date = None
        self._short_value = self._debit = self._carry_paid = 0.0
        self._cash_rejections = 0
        self.log(f"Backtest {mode} | {start} to {self._last} | LEAN US equity adjusted daily | "
                 f"revision={self.get_parameter('source-revision')} | {cfg}")

    def on_data(self, data):
        if data.bars.count == 0:
            return
        if any(not data.bars.contains_key(s.symbol) for s in self._assets):
            if self._previous_date is None:
                return  # Common history starts with the first complete cross-section.
            raise ValueError(f"Incomplete daily bars on {self.time.date()}")
        today = self.time.date()
        prices = np.array([float(data.bars[s.symbol].close) for s in self._assets])
        if today == self._previous_date:
            return
        cashbook = self.portfolio.cash_book["USD"]
        if self._previous_date is not None:
            elapsed = (today - self._previous_date).days / 365
            charge = elapsed * (self._short_value * self._cfg.borrow_bps +
                                self._debit * self._cfg.financing_bps) / 10_000
            if charge:
                cashbook.add_amount(-charge)
                self._carry_paid += charge
        shares = np.array([float(self.portfolio[s.symbol].quantity) for s in self._assets])
        self._previous_date = today
        self._short_value = np.maximum(-shares * prices, 0).sum()
        self._debit = max(-float(cashbook.amount), 0.0)
        decision = self._model.step(prices)
        if decision is None:
            return
        hours = self._assets[0].exchange.hours
        after_close = timedelta(seconds=1)
        next_close = hours.get_next_market_close(self.time + after_close, False)
        if next_close.date() > self._last:
            return
        following_close = hours.get_next_market_close(next_close + after_close, False)
        target = decision.target
        if following_close.date() > self._last:
            target = np.zeros_like(target)
        nav = float(self.portfolio.total_portfolio_value)
        desired = np.trunc(target * nav / prices)
        orders = desired - shares
        if self._cfg.long_only:
            cost_rate = (self._cfg.fee_bps + self._cfg.slippage_bps) / 10_000
            orders = limit_cash_purchases(orders, prices, float(cashbook.amount), cost_rate)
        # Submit reductions first. LEAN enforces lot sizes, margin and brokerage buying power.
        for j in sorted(range(len(orders)), key=lambda i: abs(desired[i]) - abs(shares[i])):
            quantity = int(orders[j])
            if quantity:
                self.market_on_close_order(self._assets[j].symbol, quantity,
                                           tag=f"signal {today}, fold {decision.fold}")

    def on_order_event(self, event):
        if event.status not in (OrderStatus.INVALID, OrderStatus.CANCELED):
            return
        if self._cfg.long_only and event.status == OrderStatus.INVALID:
            order = self.transactions.get_order_by_id(event.order_id)
            if order is not None and order.quantity > 0 and "insufficient buying power" in event.message.lower():
                # A gap at the next auction can exhaust cash. Keep the actual holdings and
                # recompute the target on the next signal. Sells and other errors stay visible.
                self._cash_rejections += 1
                self.log(f"Cash purchase skipped: {event.message}")
                return
        raise ValueError(f"Order {event.order_id} {event.status}: {event.message}")

    def on_end_of_algorithm(self):
        if self._model.count < 3:
            raise ValueError("Insufficient complete daily data for the training and execution windows")
        if any(self.portfolio[s.symbol].invested for s in self._assets):
            raise ValueError("Last-session liquidation did not complete; verify end-date data")
        self.log(f"Completed {self._model.count} signal sessions, modeled carry USD "
                 f"{self._carry_paid:.2f}, cash purchases skipped {self._cash_rejections}")
