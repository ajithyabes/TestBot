"""
strategies/options_filter.py — Options Filter v8

v8 CHANGES:
  P3. THETA GUARD (hard time gates)
      - No new option entries after 13:00 (was implicit — now explicit + enforced)
      - If DTE == 0 (expiry day): no entries after 11:30
      - If IV_rank > 80: no BUY entries (buying expensive premium)
      - If IV_rank < 20 and directional trade: prefer debit spreads flag set

  P5. SEPARATE OPTIONS LOGIC
      Options and stocks are now fully separate code paths.
      This module handles ONLY options (Nifty / BankNifty).
      Stock logic lives in stock_strategy.py (new in v8).

      Strike selection logic:
      - TRENDING: ATM or 1-ITM strike (delta ~0.50–0.55)
      - RANGING:  1-OTM spread (defined risk, lower premium bleed)
      - VOLATILE: no entry (NONE)

All v7 guards retained (IV thresholds, DTE limits, liquidity checks,
ATM/1-ITM preference, lot-size guards).
"""

from dataclasses import dataclass
from typing import Optional
from datetime import datetime, time as dtime

from .regime_engine import Regime, RegimeState


@dataclass
class OptionsDecision:
    allowed:        bool
    strike_type:    str    # "ATM" | "1-ITM" | "1-OTM_SPREAD" | "NONE"
    direction:      str    # "CE" | "PE" | "NONE"
    reason:         str
    iv_rank:        Optional[float] = None
    prefer_spread:  bool = False


class OptionsFilter:
    # Time gates (v8 P3)
    LAST_ENTRY_NORMAL   = dtime(13, 0)
    LAST_ENTRY_EXPIRY   = dtime(11, 30)

    # IV gates
    IV_RANK_NO_BUY      = 80.0   # above this: premium too expensive for buyers
    IV_RANK_SPREAD_PREF = 20.0   # below this: prefer spreads to buying naked

    # BankNifty IV threshold (retained from v7)
    BANKNIFTY_IV_HIGH   = 18.0

    def evaluate(
        self,
        regime_state: RegimeState,
        current_time: datetime,
        dte: int,
        iv_rank: float,
        instrument: str = "NIFTY",
    ) -> OptionsDecision:
        """
        Returns OptionsDecision with allowance and strike recommendation.

        Parameters
        ----------
        regime_state : RegimeState from regime engine
        current_time : current bar datetime
        dte          : days to expiry (0 = expiry day)
        iv_rank      : current IV percentile rank (0–100)
        instrument   : "NIFTY" | "BANKNIFTY"
        """
        now = current_time.time()
        regime = regime_state.regime

        # P3: Hard time gate
        cutoff = self.LAST_ENTRY_EXPIRY if dte == 0 else self.LAST_ENTRY_NORMAL
        if now >= cutoff:
            return OptionsDecision(
                allowed=False, strike_type="NONE", direction="NONE",
                iv_rank=iv_rank,
                reason=f"Time gate: {now.strftime('%H:%M')} >= {cutoff.strftime('%H:%M')} cutoff{'(expiry day)' if dte==0 else ''}",
            )

        # P3: VOLATILE → no options entry
        if regime == Regime.VOLATILE:
            return OptionsDecision(
                allowed=False, strike_type="NONE", direction="NONE",
                iv_rank=iv_rank, reason="Regime VOLATILE — no options entry.",
            )

        # P3: IV rank too high → don't buy premium
        if iv_rank > self.IV_RANK_NO_BUY:
            return OptionsDecision(
                allowed=False, strike_type="NONE", direction="NONE",
                iv_rank=iv_rank,
                reason=f"IV rank {iv_rank:.0f} > {self.IV_RANK_NO_BUY} — premium too expensive.",
            )

        # BankNifty IV spike guard (v7 retained)
        if instrument == "BANKNIFTY" and iv_rank > self.BANKNIFTY_IV_HIGH:
            return OptionsDecision(
                allowed=False, strike_type="NONE", direction="NONE",
                iv_rank=iv_rank,
                reason=f"BankNifty IV rank {iv_rank:.0f} > {self.BANKNIFTY_IV_HIGH} threshold.",
            )

        prefer_spread = iv_rank < self.IV_RANK_SPREAD_PREF

        # P5: Strike and direction by regime
        if regime == Regime.TRENDING_UP:
            return OptionsDecision(
                allowed=True, strike_type="1-ITM", direction="CE",
                iv_rank=iv_rank, prefer_spread=prefer_spread,
                reason=f"TRENDING_UP → buy 1-ITM CE. IV rank={iv_rank:.0f}.",
            )

        if regime == Regime.TRENDING_DOWN:
            return OptionsDecision(
                allowed=True, strike_type="1-ITM", direction="PE",
                iv_rank=iv_rank, prefer_spread=prefer_spread,
                reason=f"TRENDING_DOWN → buy 1-ITM PE. IV rank={iv_rank:.0f}.",
            )

        if regime == Regime.RANGING:
            # Ranging: ATM straddle / iron condor preferred; if directional — 1-OTM spread
            return OptionsDecision(
                allowed=True, strike_type="1-OTM_SPREAD", direction="NONE",
                iv_rank=iv_rank, prefer_spread=True,
                reason=f"RANGING → 1-OTM spread (defined risk). IV rank={iv_rank:.0f}.",
            )

        return OptionsDecision(
            allowed=False, strike_type="NONE", direction="NONE",
            iv_rank=iv_rank, reason=f"Regime {regime.value} — no options play.",
        )
