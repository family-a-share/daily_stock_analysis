# -*- coding: utf-8 -*-
"""
===========================================
A股自选股智能分析系统 - 筹码数据获取器
===========================================

职责：
1. 多数据源筹码数据获取（成本分布、主力持仓等）
2. 3 层降级策略（优先 → 7天 → 历史中位数）
3. 数据源状态标记（available / fallback / missing）
"""

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)


@dataclass
class ChipData:
    """筹码数据"""
    code: str
    name: str
    cost_average: Optional[float] = None  # 平均成本
    holder_count: Optional[int] = None  # 持股人数
    tradable_shares_count: Optional[int] = None  # 流通股数量
    institutional_holding: Optional[float] = None  # 机构持股比例
    top_10_holding: Optional[float] = None  # 前十大持股比例
    concentrated_cost_level: Optional[str] = None  # 筹码集中度：high / medium / low
    data_source_status: str = "available"  # available | fallback:7days | fallback:historical | missing
    retrieved_at: Optional[str] = None


class ChipFetcher:
    """
    筹码数据获取器 - 3 层降级策略

    Tier 1: 最近3天筹码数据 (available)
    Tier 2: 最近7天筹码数据 (fallback:7days)
    Tier 3: 历史中位数筹码 (fallback:historical)
    """

    def __init__(self):
        self.cache: Dict[str, tuple] = {}  # (data, timestamp) 缓存
        self.cache_ttl_seconds = 300  # 5分钟缓存

    def fetch(
        self,
        stock_code: str,
        stock_name: str,
        prefer_recent: bool = True
    ) -> ChipData:
        """
        获取筹码数据 - 3 层降级策略

        Args:
            stock_code: 股票代码
            stock_name: 股票名称
            prefer_recent: 优先获取最近数据

        Returns:
            ChipData 对象
        """
        # 检查缓存
        cache_key = stock_code
        if cache_key in self.cache:
            cached_data, cached_time = self.cache[cache_key]
            if time.time() - cached_time < self.cache_ttl_seconds:
                logger.debug(f"[ChipFetcher] Using cached data for {stock_code}")
                return cached_data

        # Tier 1: 最近3天筹码数据
        logger.info(f"[ChipFetcher Tier 1] Fetching recent chip data for {stock_name}({stock_code})")
        result = self._fetch_recent_chip(stock_code, stock_name, days=3)
        if result and self._is_valid_data(result):
            result.data_source_status = "available"
            self._cache_result(cache_key, result)
            return result

        # Tier 2: 最近7天筹码数据（降级）
        logger.info(
            f"[ChipFetcher Tier 2] 3-day fetch failed for {stock_name}({stock_code}), "
            "trying 7-day fallback"
        )
        result = self._fetch_recent_chip(stock_code, stock_name, days=7)
        if result and self._is_valid_data(result):
            result.data_source_status = "fallback:7days"
            self._cache_result(cache_key, result)
            return result

        # Tier 3: 历史中位数筹码（再降级）
        logger.info(
            f"[ChipFetcher Tier 3] 7-day fetch failed for {stock_name}({stock_code}), "
            "trying historical median fallback"
        )
        result = self._fetch_historical_median_chip(stock_code, stock_name)
        if result and self._is_valid_data(result):
            result.data_source_status = "fallback:historical"
            self._cache_result(cache_key, result)
            return result

        # 所有降级策略都失效
        logger.warning(
            f"[ChipFetcher] All fetch tiers failed for {stock_name}({stock_code})"
        )
        result = ChipData(
            code=stock_code,
            name=stock_name,
            data_source_status="missing",
            retrieved_at=datetime.utcnow().isoformat()
        )
        return result

    def _fetch_recent_chip(
        self,
        stock_code: str,
        stock_name: str,
        days: int = 3
    ) -> Optional[ChipData]:
        """
        获取最近 N 天的筹码数据

        可扩展以支持多个数据源：
        - Tushare (A股)
        - Futu (港股)
        - Yfinance (美股)

        Args:
            stock_code: 股票代码
            stock_name: 股票名称
            days: 时间范围（天）

        Returns:
            ChipData 或 None
        """
        try:
            # 这里是数据源集成点
            # 实际实现应该调用具体数据源 API
            # 本示例返回 None 表示暂未实现
            logger.debug(
                f"[ChipFetcher] Attempting recent chip fetch "
                f"for {stock_code} (days={days})"
            )
            return None
        except Exception as e:
            logger.warning(
                f"[ChipFetcher] Failed to fetch recent chip data "
                f"for {stock_code}: {e}"
            )
            return None

    def _fetch_historical_median_chip(
        self,
        stock_code: str,
        stock_name: str
    ) -> Optional[ChipData]:
        """
        获取历史中位数筹码数据

        用于最后的降级方案，使用历史数据的中位数作为估计值。

        Args:
            stock_code: 股票代码
            stock_name: 股票名称

        Returns:
            ChipData 或 None
        """
        try:
            # 这里是历史中位数数据源集成点
            logger.debug(
                f"[ChipFetcher] Attempting historical median fetch "
                f"for {stock_code}"
            )
            return None
        except Exception as e:
            logger.warning(
                f"[ChipFetcher] Failed to fetch historical median chip "
                f"for {stock_code}: {e}"
            )
            return None

    def _is_valid_data(self, data: ChipData) -> bool:
        """
        检查数据是否有效

        有效数据需要至少包含一个关键指标
        """
        return any([
            data.cost_average is not None,
            data.holder_count is not None,
            data.tradable_shares_count is not None,
            data.institutional_holding is not None,
            data.top_10_holding is not None,
            data.concentrated_cost_level is not None,
        ])

    def _cache_result(self, cache_key: str, result: ChipData) -> None:
        """缓存结果"""
        self.cache[cache_key] = (result, time.time())

    def clear_cache(self) -> None:
        """清空缓存"""
        self.cache.clear()


# 全局单例
_fetcher: Optional[ChipFetcher] = None


def get_chip_fetcher() -> ChipFetcher:
    """获取筹码数据获取器单例"""
    global _fetcher
    if _fetcher is None:
        _fetcher = ChipFetcher()
    return _fetcher
