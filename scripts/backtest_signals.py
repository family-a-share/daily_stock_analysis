#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===========================================
A股自选股智能分析系统 - 信号回测脚本
===========================================

职责：
1. 实现 5 级信号映射回测
2. 验证信号准确度
3. 输出回测报告

信号级别 (5-level signal mapping - Task 9):
- buy_strong (强烈买入) → 置信度 高，操作 买入，风险 低
- buy (买入) → 置信度 中，操作 买入，风险 中等
- hold (持有) → 置信度 中，操作 持有，风险 中等
- sell (卖出) → 置信度 中，操作 卖出，风险 中等
- sell_strong (强烈卖出) → 置信度 高，操作 卖出，风险 高
"""

import logging
import argparse
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class SignalLevel:
    """5 级信号映射"""
    level: str  # buy_strong | buy | hold | sell | sell_strong
    confidence: str  # 高 | 中 | 低
    action: str  # 买入 | 持有 | 卖出
    risk_level: str  # 低 | 中等 | 高
    win_rate_target: float  # 目标胜率百分比


# 5 级信号映射表
SIGNAL_LEVELS = {
    "buy_strong": SignalLevel(
        level="buy_strong",
        confidence="高",
        action="买入",
        risk_level="低",
        win_rate_target=0.70
    ),
    "buy": SignalLevel(
        level="buy",
        confidence="中",
        action="买入",
        risk_level="中等",
        win_rate_target=0.58
    ),
    "hold": SignalLevel(
        level="hold",
        confidence="中",
        action="持有",
        risk_level="中等",
        win_rate_target=0.50
    ),
    "sell": SignalLevel(
        level="sell",
        confidence="中",
        action="卖出",
        risk_level="中等",
        win_rate_target=0.58
    ),
    "sell_strong": SignalLevel(
        level="sell_strong",
        confidence="高",
        action="卖出",
        risk_level="高",
        win_rate_target=0.70
    ),
}


@dataclass
class BacktestResult:
    """回测结果"""
    stock_code: str
    stock_name: str
    signal_level: str
    confidence: str
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_profit: float
    avg_loss: float
    profit_factor: float
    backtest_date: str


class SignalValidator:
    """信号验证器"""

    def __init__(self):
        self.results: List[BacktestResult] = []

    def validate_signal(
        self,
        stock_code: str,
        stock_name: str,
        signal_level: str,
        historical_trades: List[Dict[str, Any]]
    ) -> Optional[BacktestResult]:
        """
        验证信号准确度

        Args:
            stock_code: 股票代码
            stock_name: 股票名称
            signal_level: 信号级别 (buy_strong|buy|hold|sell|sell_strong)
            historical_trades: 历史交易数据

        Returns:
            BacktestResult 对象
        """
        if signal_level not in SIGNAL_LEVELS:
            logger.warning(f"Unknown signal level: {signal_level}")
            return None

        if not historical_trades:
            logger.warning(f"No historical trades for {stock_code}")
            return None

        # 计算胜率
        total_trades = len(historical_trades)
        winning_trades = sum(1 for trade in historical_trades if trade.get('profit', 0) > 0)
        losing_trades = total_trades - winning_trades
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        # 计算平均收益和损失
        profits = [trade.get('profit', 0) for trade in historical_trades if trade.get('profit', 0) > 0]
        losses = [abs(trade.get('profit', 0)) for trade in historical_trades if trade.get('profit', 0) < 0]
        avg_profit = sum(profits) / len(profits) if profits else 0
        avg_loss = sum(losses) / len(losses) if losses else 0
        profit_factor = avg_profit / avg_loss if avg_loss > 0 else 0

        result = BacktestResult(
            stock_code=stock_code,
            stock_name=stock_name,
            signal_level=signal_level,
            confidence=SIGNAL_LEVELS[signal_level].confidence,
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            avg_profit=avg_profit,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
            backtest_date=datetime.now().isoformat()
        )

        self.results.append(result)
        return result

    def generate_report(self) -> str:
        """生成回测报告"""
        if not self.results:
            return "No backtest results available"

        report_lines = [
            "=" * 80,
            "信号级别回测报告",
            "=" * 80,
            ""
        ]

        for result in self.results:
            signal_config = SIGNAL_LEVELS[result.signal_level]
            report_lines.extend([
                f"股票: {result.stock_name}({result.stock_code})",
                f"信号级别: {result.signal_level} (置信度: {result.confidence}, 风险: {signal_config.risk_level})",
                f"总交易数: {result.total_trades}",
                f"胜率: {result.win_rate:.2%} (目标: {signal_config.win_rate_target:.2%})",
                f"赢家: {result.winning_trades}, 亏家: {result.losing_trades}",
                f"平均收益: {result.avg_profit:.4f}, 平均损失: {result.avg_loss:.4f}",
                f"利润因子: {result.profit_factor:.4f}",
                f"回测日期: {result.backtest_date}",
                ""
            ])

        return "\n".join(report_lines)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Signal level backtest validator")
    parser.add_argument("--signal", required=True, help="Signal level to validate")
    parser.add_argument("--stock-code", required=True, help="Stock code")
    parser.add_argument("--stock-name", required=True, help="Stock name")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    # 示例：创建验证器
    validator = SignalValidator()

    # 示例：回测历史数据
    example_trades = [
        {"profit": 0.05},
        {"profit": 0.03},
        {"profit": -0.02},
        {"profit": 0.04},
        {"profit": 0.06}
    ]

    result = validator.validate_signal(
        args.stock_code,
        args.stock_name,
        args.signal,
        example_trades
    )

    if result:
        print(validator.generate_report())


if __name__ == "__main__":
    main()
