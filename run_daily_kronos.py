#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
集成脚本：每日运行Kronos预测并保存数据

使用方式:
    # 运行今天的预测
    python run_daily_kronos.py

    # 运行指定日期的预测
    python run_daily_kronos.py --date 2026-12-01

    # 仅测试（完整推理，不写 kronos_predictions）
    python run_daily_kronos.py --dry-run

增量规则：每只股票的 stock_daily 最新交易日不比 kronos_predictions 中
同模型最新 origin_date 新时跳过；全部跳过时 exit 0。

行情拉取：推理前先从行情数据源拉取目标股票最近 30 个交易日的已收盘日线，
UPSERT 写入 stock_daily（--skip-fetch 跳过）；某只股票拉取失败时仍用库里已有 K 线推理。

退出码: 0 成功或全部跳过 / 1 推理或写库失败 / 2 有股票 K 线不足 --lookback（不推理、不写库）
        / 3 推理正常但有股票行情拉取失败
"""

import sys
import os
import argparse
import logging
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.services.kronos_runner import KronosRunner
from src.data_layer.kronos_models import Base as KronosBase
from src.services.resource_limiter import ResourceLimiter, get_resource_limits

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# 4只目标股票
TARGET_STOCKS = [
    ("000009", "中国宝安"),
    ("000049", "德赛电池"),
    ("002340", "格林美"),
    ("600703", "三安光电"),
]


def refresh_daily_bars(db_path: Path, prediction_date: date) -> list:
    """推理前从行情数据源拉取目标股票最近 30 个交易日的日线，UPSERT 写入 stock_daily。

    只写已收盘的 K 线：北京时间 15:30 之前不写当天的 K 线，也不写 prediction_date 之后的。
    返回拉取失败的股票代码；失败不阻止推理，推理继续使用库里已有的 K 线。
    """
    from zoneinfo import ZoneInfo

    import pandas as pd

    from data_provider import DataFetcherManager
    from src.storage import DatabaseManager

    now_cn = datetime.now(ZoneInfo("Asia/Shanghai"))
    last_closed = now_cn.date() if now_cn.time() >= dtime(15, 30) else now_cn.date() - timedelta(days=1)
    cutoff = min(prediction_date, last_closed)
    logger.info(f"Refreshing stock_daily (closed bars up to {cutoff})...")

    db = DatabaseManager(db_url=f"sqlite:///{db_path.resolve()}")
    manager = DataFetcherManager()
    failed = []
    for code, name in TARGET_STOCKS:
        try:
            df, source = manager.get_daily_data(code, end_date=cutoff.strftime("%Y-%m-%d"), days=30)
            if df is None or df.empty:
                raise ValueError("data source returned no rows")
            raw = df["date"] if "date" in df.columns else pd.Series(df.index, index=df.index)
            bar_dates = pd.to_datetime(raw, errors="coerce")
            if isinstance(bar_dates.dtype, pd.DatetimeTZDtype):
                bar_dates = bar_dates.dt.tz_localize(None)
            keep = bar_dates.notna() & (bar_dates.dt.date <= cutoff)
            df = df.loc[keep].copy()
            if df.empty:
                raise ValueError(f"no closed bars on or before {cutoff}")
            added = db.save_daily_data(df, code, source)
            latest = bar_dates[keep].max().date()
            logger.info(f"Refreshed {name}({code}) from {source}: latest bar {latest}, {added} new rows")
        except Exception as e:
            logger.error(f"Market data refresh failed for {name}({code}): {e}")
            failed.append(code)
    return failed


def main():
    parser = argparse.ArgumentParser(description="运行Kronos每日预测")
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="预测日期 (YYYY-MM-DD)，默认今天"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="测试运行（不保存数据库）"
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default="data/stock_analysis.db",
        help="数据库路径"
    )
    parser.add_argument(
        "--lookback",
        type=int,
        default=400,
        help="回溯K线数量"
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=30,
        help="预测未来K线数量"
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=100,
        help="Kronos采样次数"
    )
    parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="跳过推理前的行情拉取（只用库里已有的 K 线）"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="运行设备"
    )

    args = parser.parse_args()

    # 解析日期
    if args.date:
        prediction_date = datetime.strptime(args.date, "%Y-%m-%d").date()
    else:
        prediction_date = date.today()

    logger.info(f"\n{'='*70}")
    logger.info(f"🚀 Kronos Daily Prediction Runner")
    logger.info(f"{'='*70}")
    logger.info(f"Prediction Date: {prediction_date}")
    logger.info(f"Target Stocks: {len(TARGET_STOCKS)}")
    logger.info(f"Lookback: {args.lookback} bars")
    logger.info(f"Horizon: {args.horizon} bars")
    logger.info(f"Device: {args.device}")
    logger.info(f"Dry Run: {args.dry_run}")
    logger.info(f"Fetch market data: {not args.skip_fetch}")
    logger.info(f"{'='*70}\n")

    # 连接数据库
    db_path = Path(args.db_path)
    if not db_path.exists():
        logger.error(f"❌ Database not found: {db_path}")
        return 1

    fetch_failed = [] if args.skip_fetch else refresh_daily_bars(db_path, prediction_date)

    db_url = f"sqlite:///{db_path}"
    engine = create_engine(db_url, echo=False)

    # 创建kronos_predictions表（如果不存在）
    logger.info("Ensuring kronos_predictions table exists...")
    KronosBase.metadata.create_all(engine)

    # 创建session
    Session = sessionmaker(bind=engine)
    session = Session()
    connection = engine.raw_connection()

    try:
        # 获取资源限制配置
        limits = get_resource_limits()

        # 初始化资源限制器
        limiter = ResourceLimiter(
            max_memory_mb=limits["max_memory_mb"],
            max_cpu_percent=limits["max_cpu_percent"],
            timeout_seconds=limits["timeout_seconds"],
            enable_strict_mode=limits["enable_strict_mode"]
        )
        limiter.start_monitoring()
        logger.info(f"Resource limits: {limits}")

        # 初始化Kronos运行器
        runner = KronosRunner(
            kronos_path="/opt/family-a-share/Kronos",
            model_name="Kronos-base",
            tokenizer_name="Kronos-Tokenizer-base",
            lookback_bars=args.lookback,
            pred_horizon_bars=args.horizon,
            sample_count=args.sample_count,
            device=args.device
        )

        # 运行预测
        if args.dry_run:
            logger.info("DRY RUN: full inference, kronos_predictions will NOT be written\n")

        summary = runner.run_daily_predictions(
            db_connection=connection,
            db_session=None if args.dry_run else session,
            stock_codes=TARGET_STOCKS,
            prediction_date=prediction_date,
            dry_run=args.dry_run,
        )
        results = summary["results"]

        # 检查最终资源状态
        if not limiter.check_resources():
            logger.warning("⚠️ Resource limits reached during execution")

        # 输出统计
        stats = limiter.get_stats()
        logger.info(f"\n{'='*70}")
        logger.info(f"📊 Resource Usage")
        logger.info(f"{'='*70}")
        logger.info(f"Memory: {stats['memory_mb']:.1f} MB")
        logger.info(f"CPU: {stats['cpu_percent']:.1f}%")
        logger.info(f"Elapsed: {stats['elapsed_seconds']:.1f}s")

        # 输出汇总
        logger.info(f"\n{'='*70}")
        logger.info(f"📊 Prediction Summary")
        logger.info(f"{'='*70}")

        for result in results:
            logger.info(f"\n{result['stock_code']} ({result['stock_name']})")
            logger.info(f"  Origin: {result['origin_date']}, Close: {result['origin_close']:.2f}")
            logger.info(f"  Trend: {result['pred_trend']}")
            logger.info(f"  Close Range: {result['pred_close_min']:.2f} - {result['pred_close_max']:.2f}")
            logger.info(f"  Execution: {result['execution_time_seconds']:.2f}s")

        logger.info(
            f"\nPredicted: {len(results)}, skipped (no new bar): {len(summary['skipped'])}, "
            f"insufficient history: {len(summary['insufficient'])}, failed: {len(summary['failed'])}"
        )

        if summary["insufficient"]:
            logger.error(
                f"Fewer than {args.lookback} bars for: {', '.join(summary['insufficient'])}; nothing written"
            )
            return 2

        if summary["failed"]:
            logger.error(f"Failed stocks: {', '.join(summary['failed'])}")
            return 1

        if fetch_failed:
            logger.error(
                f"Market data refresh failed for: {', '.join(fetch_failed)}; "
                f"those stocks used existing stock_daily bars"
            )
            return 3

        if not results:
            logger.info("No new trading-day data for any stock; nothing to do")
            return 0

        if not args.dry_run:
            logger.info(f"All predictions saved to database: {db_path}")

        return 0

    except Exception as e:
        logger.error(f"\n❌ Fatal error: {e}", exc_info=True)
        return 1

    finally:
        connection.close()
        session.close()
        engine.dispose()


if __name__ == "__main__":
    sys.exit(main())
