# -*- coding: utf-8 -*-
"""
Kronos模型运行器 - 每日调用Kronos预测并保存数据
"""

import sys
import os
import json
import time
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class InsufficientHistoryError(ValueError):
    """可用 K 线少于 lookback_bars 时抛出"""


class KronosRunner:
    """
    Kronos模型运行器

    职责：
    1. 从stock_daily表获取历史OHLCV数据
    2. 调用Kronos模型进行预测
    3. 保存预测结果到kronos_predictions表
    """

    def __init__(
        self,
        kronos_path: str = "/opt/family-a-share/Kronos",
        model_name: str = "Kronos-base",
        tokenizer_name: str = "Kronos-Tokenizer-base",
        lookback_bars: int = 400,
        pred_horizon_bars: int = 30,
        sample_count: int = 100,
        device: str = "cpu",
    ):
        self.kronos_path = Path(kronos_path)
        self.model_name = model_name
        self.tokenizer_name = tokenizer_name
        self.lookback_bars = lookback_bars
        self.pred_horizon_bars = pred_horizon_bars
        self.sample_count = sample_count
        self.device = device

        # 添加Kronos到Python路径
        if str(self.kronos_path) not in sys.path:
            sys.path.insert(0, str(self.kronos_path))

        # 延迟导入Kronos模块（避免启动时加载）
        self._predictor = None

    def _load_predictor(self):
        """延迟加载Kronos预测器"""
        if self._predictor is not None:
            return self._predictor

        logger.info(
            f"Loading Kronos model: {self.model_name} "
            f"(HF_HOME={os.environ.get('HF_HOME')}, HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')})"
        )

        try:
            from model import Kronos, KronosTokenizer, KronosPredictor

            tokenizer = KronosTokenizer.from_pretrained(f"NeoQuasar/{self.tokenizer_name}")
            model = Kronos.from_pretrained(f"NeoQuasar/{self.model_name}")

            if self.device == "cuda" and not model.device.type == "cuda":
                model = model.to("cuda")

            self._predictor = KronosPredictor(model, tokenizer, max_context=512)
            logger.info(f"✅ Kronos model loaded on {self.device}")

            return self._predictor

        except Exception as e:
            logger.error(f"Failed to load Kronos model: {e}")
            raise

    def fetch_historical_data(
        self,
        db_connection,
        stock_code: str,
        end_date: date,
        lookback_bars: int
    ) -> pd.DataFrame:
        """
        从stock_daily表获取历史数据

        Args:
            db_connection: SQLAlchemy connection
            stock_code: 股票代码
            end_date: 截止日期
            lookback_bars: 需要的K线数量

        Returns:
            DataFrame with columns: date, open, high, low, close, volume, amount
        """
        query = """
        SELECT date, open, high, low, close, volume, amount
        FROM stock_daily
        WHERE code = ?
          AND date <= ?
        ORDER BY date DESC
        LIMIT ?
        """

        df = pd.read_sql_query(
            query,
            db_connection,
            params=(stock_code, end_date.isoformat(), lookback_bars)
        )

        if df.empty:
            raise InsufficientHistoryError(f"No historical data found for {stock_code} up to {end_date}")

        if len(df) < lookback_bars:
            raise InsufficientHistoryError(
                f"{stock_code}: only {len(df)} bars available up to {end_date}, need {lookback_bars}"
            )

        # 反转为升序
        df = df.iloc[::-1].reset_index(drop=True)

        # 验证数据完整性
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in required_cols:
            if df[col].isna().any():
                logger.warning(f"Stock {stock_code} has {df[col].isna().sum()} NaN in {col}")

        # 填充amount（如果缺失）
        if df['amount'].isna().all() or (df['amount'] == 0).all():
            df['amount'] = df['close'] * df['volume']

        logger.info(f"Fetched {len(df)} bars for {stock_code}, range: {df['date'].iloc[0]} to {df['date'].iloc[-1]}")

        return df

    @staticmethod
    def _to_date(value) -> Optional[date]:
        if value is None:
            return None
        return date.fromisoformat(str(value)[:10])

    def get_latest_bar_date(self, db_connection, stock_code: str, end_date: date) -> Optional[date]:
        """stock_daily 中该股票截至 end_date 的最新交易日"""
        cursor = db_connection.cursor()
        try:
            cursor.execute(
                "SELECT MAX(date) FROM stock_daily WHERE code = ? AND date <= ?",
                (stock_code, end_date.isoformat()),
            )
            row = cursor.fetchone()
        finally:
            cursor.close()
        return self._to_date(row[0] if row else None)

    def get_latest_origin_date(self, db_connection, stock_code: str) -> Optional[date]:
        """kronos_predictions 中该股票、该模型最新的 origin_date"""
        cursor = db_connection.cursor()
        try:
            cursor.execute(
                "SELECT MAX(origin_date) FROM kronos_predictions WHERE stock_code = ? AND model_name = ?",
                (stock_code, self.model_name),
            )
            row = cursor.fetchone()
        finally:
            cursor.close()
        return self._to_date(row[0] if row else None)

    def run_prediction(
        self,
        stock_code: str,
        stock_name: str,
        historical_df: pd.DataFrame,
        prediction_date: date
    ) -> Dict:
        """
        运行Kronos预测

        Args:
            stock_code: 股票代码
            stock_name: 股票名称
            historical_df: 历史数据DataFrame
            prediction_date: 预测生成日期

        Returns:
            {
                "stock_code": str,
                "stock_name": str,
                "prediction_date": date,
                "origin_date": date,
                "origin_close": float,
                "prediction_data": dict,  # {"dates": [...], "open": [...], ...}
                "pred_close_mean": float,
                "pred_close_max": float,
                "pred_close_min": float,
                "pred_trend": str,
                "execution_time_seconds": float
            }
        """
        start_time = time.time()

        # 准备输入数据（Kronos 的 calc_time_stamps 用 .dt，需要 datetime64 的 Series）
        window = historical_df.tail(self.lookback_bars).reset_index(drop=True)
        x_df = window[['open', 'high', 'low', 'close', 'volume', 'amount']]
        x_timestamp = pd.Series(pd.to_datetime(window['date']))

        # 预测起点 = 库里最新一根 K 线（不按日历推算）
        origin_date = pd.to_datetime(window["date"].iloc[-1])
        origin_close = float(window["close"].iloc[-1])

        # 生成未来时间戳（工作日近似，不含 A 股节假日）
        y_timestamp = pd.Series(pd.bdate_range(
            start=origin_date + timedelta(days=1),
            periods=self.pred_horizon_bars
        ))

        logger.info(f"Running Kronos prediction for {stock_code} ({stock_name})")
        logger.info(f"  Origin: {origin_date.date()}, Close: {origin_close:.2f}")
        logger.info(f"  Lookback: {len(x_df)} bars, Horizon: {self.pred_horizon_bars} bars")

        # 加载预测器
        predictor = self._load_predictor()

        # 执行预测
        pred_df = predictor.predict(
            df=x_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=self.pred_horizon_bars,
            T=1.0,
            top_p=0.9,
            sample_count=self.sample_count,
            verbose=False
        )

        execution_time = time.time() - start_time

        # 转换为JSON可序列化的格式
        prediction_data = {
            "dates": [d.strftime("%Y-%m-%d") for d in y_timestamp],
            "open": pred_df['open'].tolist(),
            "high": pred_df['high'].tolist(),
            "low": pred_df['low'].tolist(),
            "close": pred_df['close'].tolist(),
            "volume": pred_df['volume'].tolist(),
            "amount": pred_df['amount'].tolist() if 'amount' in pred_df else []
        }

        # 计算统计摘要
        pred_close_mean = float(pred_df['close'].mean())
        pred_close_max = float(pred_df['close'].max())
        pred_close_min = float(pred_df['close'].min())

        # 趋势判断
        final_close = pred_df['close'].iloc[-1]
        change_pct = (final_close - origin_close) / origin_close * 100

        if change_pct > 5:
            pred_trend = "上涨"
        elif change_pct < -5:
            pred_trend = "下跌"
        else:
            pred_trend = "震荡"

        logger.info(f"✅ Prediction completed in {execution_time:.2f}s")
        trend_label = {"上涨": "up", "下跌": "down"}.get(pred_trend, "sideways")
        logger.info(f"  Trend: {trend_label}, Change: {change_pct:+.2f}%")
        logger.info(f"  Predicted close range: {pred_close_min:.2f} - {pred_close_max:.2f}")

        return {
            "stock_code": stock_code,
            "stock_name": stock_name,
            "prediction_date": prediction_date,
            "origin_date": origin_date.date(),
            "origin_close": origin_close,
            "prediction_data": prediction_data,
            "pred_close_mean": pred_close_mean,
            "pred_close_max": pred_close_max,
            "pred_close_min": pred_close_min,
            "pred_trend": pred_trend,
            "execution_time_seconds": execution_time,
            "model_name": self.model_name,
            "lookback_bars": self.lookback_bars,
            "pred_horizon_bars": self.pred_horizon_bars,
            "sample_count": self.sample_count
        }

    def save_prediction(self, db_session, prediction_result: Dict):
        """
        保存预测结果到数据库

        Args:
            db_session: SQLAlchemy session
            prediction_result: run_prediction返回的结果字典
        """
        from src.data_layer.kronos_models import KronosPrediction

        # 检查是否已存在
        existing = db_session.query(KronosPrediction).filter_by(
            stock_code=prediction_result["stock_code"],
            prediction_date=prediction_result["prediction_date"]
        ).first()

        if existing:
            logger.info(f"Updating existing prediction for {prediction_result['stock_code']}")
            existing.origin_date = prediction_result["origin_date"]
            existing.origin_close = prediction_result["origin_close"]
            existing.prediction_data = json.dumps(prediction_result["prediction_data"], ensure_ascii=False)
            existing.pred_close_mean = prediction_result["pred_close_mean"]
            existing.pred_close_max = prediction_result["pred_close_max"]
            existing.pred_close_min = prediction_result["pred_close_min"]
            existing.pred_trend = prediction_result["pred_trend"]
            existing.execution_time_seconds = prediction_result["execution_time_seconds"]
        else:
            logger.info(f"Creating new prediction record for {prediction_result['stock_code']}")
            new_prediction = KronosPrediction(
                stock_code=prediction_result["stock_code"],
                stock_name=prediction_result["stock_name"],
                prediction_date=prediction_result["prediction_date"],
                origin_date=prediction_result["origin_date"],
                origin_close=prediction_result["origin_close"],
                model_name=prediction_result["model_name"],
                lookback_bars=prediction_result["lookback_bars"],
                pred_horizon_bars=prediction_result["pred_horizon_bars"],
                sample_count=prediction_result["sample_count"],
                prediction_data=json.dumps(prediction_result["prediction_data"], ensure_ascii=False),
                pred_close_mean=prediction_result["pred_close_mean"],
                pred_close_max=prediction_result["pred_close_max"],
                pred_close_min=prediction_result["pred_close_min"],
                pred_trend=prediction_result["pred_trend"],
                execution_time_seconds=prediction_result["execution_time_seconds"]
            )
            db_session.add(new_prediction)

        db_session.commit()
        logger.info(f"✅ Saved prediction to database")

    def run_daily_predictions(
        self,
        db_connection,
        db_session,
        stock_codes: List[Tuple[str, str]],
        prediction_date: Optional[date] = None,
        dry_run: bool = False,
    ) -> Dict[str, list]:
        """
        批量运行每日预测（增量：只预测有新交易日数据的股票）

        流程：
        1. 每只股票比较 stock_daily 最新交易日与 kronos_predictions 中该模型最新 origin_date，
           不比它新就跳过；
        2. 待预测股票中任一只 K 线不足 lookback_bars：不推理、不写库，直接返回；
        3. 逐只推理；dry_run 时不写 kronos_predictions。

        Args:
            db_connection: DBAPI connection (用于查询)
            db_session: SQLAlchemy session (用于写入，dry_run 时可为 None)
            stock_codes: [(code, name), ...] 股票列表
            prediction_date: 预测日期（默认今天），只取不晚于该日的 K 线
            dry_run: True 时完整推理但不写库

        Returns:
            {"results": [...], "skipped": [code], "insufficient": [code], "failed": [code]}
        """
        if prediction_date is None:
            prediction_date = date.today()

        summary: Dict[str, list] = {"results": [], "skipped": [], "insufficient": [], "failed": []}
        planned = []

        # 1-2. 判断是否有新数据、K 线是否足够（不加载模型）
        for stock_code, stock_name in stock_codes:
            latest_bar = self.get_latest_bar_date(db_connection, stock_code, prediction_date)
            last_origin = self.get_latest_origin_date(db_connection, stock_code)

            if latest_bar is not None and last_origin is not None and latest_bar <= last_origin:
                logger.info(
                    f"{stock_code}: skipped, no new bar (latest bar {latest_bar}, "
                    f"last {self.model_name} origin {last_origin})"
                )
                summary["skipped"].append(stock_code)
                continue

            try:
                historical_df = self.fetch_historical_data(
                    db_connection, stock_code, prediction_date, self.lookback_bars
                )
            except InsufficientHistoryError as e:
                logger.error(f"Insufficient history: {e}")
                summary["insufficient"].append(stock_code)
                continue

            logger.info(
                f"{stock_code}: new bar {latest_bar} (last {self.model_name} origin {last_origin}), queued"
            )
            planned.append((stock_code, stock_name, historical_df))

        if summary["insufficient"]:
            logger.error(
                f"Aborted before inference: {len(summary['insufficient'])} stock(s) have fewer than "
                f"{self.lookback_bars} bars; nothing written"
            )
            return summary

        if not planned:
            logger.info("All stocks skipped: no new trading-day data since last prediction")
            return summary

        # 3. 推理并写库
        for stock_code, stock_name, historical_df in planned:
            try:
                logger.info(f"\n{'='*70}")
                logger.info(f"Processing {stock_code} ({stock_name})")
                logger.info(f"{'='*70}")

                prediction_result = self.run_prediction(
                    stock_code, stock_name, historical_df, prediction_date
                )

                if dry_run:
                    logger.info(f"Dry run: prediction for {stock_code} not saved")
                else:
                    self.save_prediction(db_session, prediction_result)

                summary["results"].append(prediction_result)

            except Exception as e:
                logger.error(f"Failed to process {stock_code}: {e}", exc_info=True)
                summary["failed"].append(stock_code)
                if db_session is not None:
                    db_session.rollback()

        logger.info(f"\n{'='*70}")
        logger.info(
            f"Completed {len(summary['results'])}/{len(planned)} predictions "
            f"(skipped {len(summary['skipped'])}, failed {len(summary['failed'])})"
        )
        logger.info(f"{'='*70}")

        return summary
