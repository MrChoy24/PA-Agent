"""Unit tests for trade_metrics helpers."""
from __future__ import annotations

from pa_agent.util.trade_metrics import (
    adjust_decision_stop_for_tp1_rr_cap,
    compute_risk_reward,
    format_estimated_win_rate,
    format_estimated_win_rate_reasoning,
    is_long_direction,
    max_risk_reward_ratio,
    min_risk_reward_ratio,
    widen_stop_for_tp1_rr_cap,
)


def test_is_long_direction():
    assert is_long_direction("做多") is True
    assert is_long_direction("做空") is False


def test_compute_risk_reward_short():
    rr = compute_risk_reward(4541, 4510, 4553, "做空")
    assert rr is not None
    assert rr["risk"] == 12
    assert rr["reward"] == 31


def test_rr_bounds_all_stances_share_one_floor() -> None:
    for stance in ("conservative", "balanced", "aggressive", "extreme_aggressive", None):
        assert min_risk_reward_ratio(stance) == 1.0
    # 2026-11-24 方案 C：上限从 1.0 抬到 3.0（下方 floor 仍是 1.0）。
    assert max_risk_reward_ratio() == 3.0


def test_widen_stop_for_tp1_rr_cap_long():
    # entry=100, tp=110, stop=99 -> risk=1, reward=10, RR=10 > 3.0 → 仍要撑到 RR≤3
    widened = widen_stop_for_tp1_rr_cap(100.0, 110.0, 99.0, "做多", tick=0.01)
    assert widened is not None
    assert widened < 99.0
    rr = compute_risk_reward(100.0, 110.0, widened, "做多")
    assert rr is not None
    assert rr["ratio"] <= 3.0 + 1e-9


def test_stop_is_left_alone_when_rr_is_within_the_three_to_one_cap():
    """方案 C 的核心：1.0≤RR≤3.0 时结构止损一个字都不动。"""
    # entry=100, tp=110, stop=95 -> risk=5, reward=10, RR=2.0（在 1~3 之间）
    assert widen_stop_for_tp1_rr_cap(100.0, 110.0, 95.0, "做多", tick=0.01) == 95.0
    decision = {
        "order_type": "限价单",
        "order_direction": "做多",
        "entry_price": 100.0,
        "take_profit_price": 110.0,
        "stop_loss_price": 95.0,
    }
    assert adjust_decision_stop_for_tp1_rr_cap(decision, tick=0.01) is False
    assert decision["stop_loss_price"] == 95.0


def test_widen_stop_for_tp1_rr_cap_short():
    # entry=100, tp=90, stop=101 -> risk=1, reward=10, RR=10 > 3.0 → 仍要撑到 RR≤3
    widened = widen_stop_for_tp1_rr_cap(100.0, 90.0, 101.0, "做空", tick=0.01)
    assert widened is not None
    assert widened > 101.0
    rr = compute_risk_reward(100.0, 90.0, widened, "做空")
    assert rr is not None
    assert rr["ratio"] <= 3.0 + 1e-9


def test_adjust_decision_stop_for_tp1_rr_cap_mutates_decision():
    decision = {
        "order_type": "限价单",
        "order_direction": "做多",
        "entry_price": 100.0,
        "take_profit_price": 110.0,
        "stop_loss_price": 99.0,
    }
    assert adjust_decision_stop_for_tp1_rr_cap(decision, tick=0.01)
    rr = compute_risk_reward(
        decision["entry_price"],
        decision["take_profit_price"],
        decision["stop_loss_price"],
        decision["order_direction"],
    )
    assert rr is not None
    # 浮点误差：实测 3.0000000000000044，与生产侧 `+1e-9` 的容差一致即可。
    assert rr["ratio"] <= 3.0 + 1e-9


def test_format_estimated_win_rate_from_model_field():
    decision = {
        "estimated_win_rate": 47,
        "estimated_win_rate_reasoning": "宽通道顺势，方程用 47%",
    }
    assert format_estimated_win_rate(decision) == "47%"
    assert "47" in format_estimated_win_rate_reasoning(decision)
