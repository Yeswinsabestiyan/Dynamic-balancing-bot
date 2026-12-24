"""Training callbacks for logging reward terms and evaluation metrics."""

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class BalanceMetricsCallback(BaseCallback):
    """Logs episode pitch error, survival, and reward breakdown to TensorBoard."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._ep_pitch_errs: list[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for idx, info in enumerate(infos):
            if "gt_pitch_err_rad" in info:
                self._ep_pitch_errs.append(abs(float(np.rad2deg(info["gt_pitch_err_rad"]))))
            if idx < len(dones) and dones[idx] and self._ep_pitch_errs:
                self.logger.record("balance/mean_abs_pitch_err_deg", float(np.mean(self._ep_pitch_errs)))
                self._ep_pitch_errs.clear()
        return True
