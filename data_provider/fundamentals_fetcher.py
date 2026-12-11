# -*- coding: utf-8 -*-
"""
===========================================
A股自选股智能分析系统 - 基本面数据获取器
===========================================

职责：
1. 多数据源基本面数据获取（PE、PB、ROE 等）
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
class FundamentalsData:
    """基本面数据"""
    code: str
    name: str
    pe_ratio: Optional[float] = None
    pb_ratio: Optional[float] = None
    roe: Optional[float] = None
    revenue: Optional[float] = None
    net_profit: Optional[float] = None
    data_source_status: str = "available"  # available | fallback:7days | fallback:historical | missing
    retrieved_at: Optional[str] = None


class FundamentalsFetcher:
    """
    基本面数据获取器 - 3 层降级策略

    Tier 1: 最近3天数据 (available)
    Tier 2: 最近7天数据 (fallback:7days)
    Tier 3: 历史中位数 (fallback:historical)
    """

    def __init__(self):
        self.cache: Dict[str, tuple] = {}  # (data, timestamp) 缓存
        self.cache_ttl_seconds = 300  # 5分钟缓存

    def fetch(
        self,
        stock_code: str,
        stock_name: str,
        prefer_recent: bool = True
    ) -> FundamentalsData:
        """
        获取基本面数据 - 3 层降级策略

        Args:
            stock_code: 股票代码
            stock_name: 股票名称
            prefer_recent: 优先获取最近数据

        Returns:
            FundamentalsData 对象
        """
        # 检查缓存
        cache_key = stock_code
        if cache_key in self.cache:
            cached_data, cached_time = self.cache[cache_key]
            if time.time() - cached_time < self.cache_ttl_seconds:
                logger.debug(f"[FundamentalsFetcher] Using cached data for {stock_code}")
                return cached_data

        # Tier 1: 最近3天数据
        logger.info(f"[FundamentalsFetcher Tier 1] Fetching recent data for {stock_name}({stock_code})")
        result = self._fetch_recent_fundamentals(stock_code, stock_name, days=3)
        if result and self._is_valid_data(result):
            result.data_source_status = "available"
            self._cache_result(cache_key, result)
            return result

        # Tier 2: 最近7天数据（降级）
        logger.info(
            f"[FundamentalsFetcher Tier 2] 3-day fetch failed for {stock_name}({stock_code}), "
            "trying 7-day fallback"
        )
        result = self._fetch_recent_fundamentals(stock_code, stock_name, days=7)
        if result and self._is_valid_data(result):
            result.data_source_status = "fallback:7days"
            self._cache_result(cache_key, result)
            return result

        # Tier 3: 历史中位数（再降级）
        logger.info(
            f"[FundamentalsFetcher Tier 3] 7-day fetch failed for {stock_name}({stock_code}), "
            "trying historical median fallback"
        )
        result = self._fetch_historical_median(stock_code, stock_name)
        if result and self._is_valid_data(result):
            result.data_source_status = "fallback:historical"
            self._cache_result(cache_key, result)
            return result

        # 所有降级策略都失效
        logger.warning(
            f"[FundamentalsFetcher] All fetch tiers failed for {stock_name}({stock_code})"
        )
        result = FundamentalsData(
            code=stock_code,
            name=stock_name,
            data_source_status="missing",
            retrieved_at=datetime.utcnow().isoformat()
        )
        return result

    def _fetch_recent_fundamentals(
        self,
        stock_code: str,
        stock_name: str,
        days: int = 3
    ) -> Optional[FundamentalsData]:
        """
        获取最近 N 天的基本面数据

        可扩展以支持多个数据源：
        - Tushare
        - AkShare
        - Baostock
        - Yfinance (美股)

        Args:
            stock_code: 股票代码
            stock_name: 股票名称
            days: 时间范围（天）

        Returns:
            FundamentalsData 或 None
        """
        try:
            # 这里是数据源集成点
            # 实际实现应该调用具体数据源 API
            # 本示例返回 None 表示暂未实现
            logger.debug(
                f"[FundamentalsFetcher] Attempting recent fundamentals fetch "
                f"for {stock_code} (days={days})"
            )
            return None
        except Exception as e:
            logger.warning(
                f"[FundamentalsFetcher] Failed to fetch recent fundamentals "
                f"for {stock_code}: {e}"
            )
            return None

    def _fetch_historical_median(
        self,
        stock_code: str,
        stock_name: str
    ) -> Optional[FundamentalsData]:
        """
        获取历史中位数基本面数据

        用于最后的降级方案，使用历史数据的中位数作为估计值。

        Args:
            stock_code: 股票代码
            stock_name: 股票名称

        Returns:
            FundamentalsData 或 None
        """
        try:
            # 这里是历史中位数数据源集成点
            logger.debug(
                f"[FundamentalsFetcher] Attempting historical median fetch "
                f"for {stock_code}"
            )
            return None
        except Exception as e:
            logger.warning(
                f"[FundamentalsFetcher] Failed to fetch historical median "
                f"for {stock_code}: {e}"
            )
            return None

    def _is_valid_data(self, data: FundamentalsData) -> bool:
        """
        检查数据是否有效

        有效数据需要至少包含一个关键指标
        """
        return any([
            data.pe_ratio is not None,
            data.pb_ratio is not None,
            data.roe is not None,
            data.revenue is not None,
            data.net_profit is not None,
        ])

    def _cache_result(self, cache_key: str, result: FundamentalsData) -> None:
        """缓存结果"""
        self.cache[cache_key] = (result, time.time())

    def clear_cache(self) -> None:
        """清空缓存"""
        self.cache.clear()


# 全局单例
_fetcher: Optional[FundamentalsFetcher] = None


def get_fundamentals_fetcher() -> FundamentalsFetcher:
    """获取基本面数据获取器单例"""
    global _fetcher
    if _fetcher is None:
        _fetcher = FundamentalsFetcher()
    return _fetcher
