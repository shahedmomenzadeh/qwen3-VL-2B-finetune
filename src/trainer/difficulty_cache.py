import json
import logging
import os
import random
from collections import OrderedDict
from typing import Any, Dict, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


class DifficultyCache:
    """
    Online difficulty cache supporting:
      - GRESO (GRPO with Efficient Selective Rollouts, arXiv:2506.02177): tracks per-prompt
        EMA pass rate and skips saturated prompts (p >= 0.95) before rollout generation with
        probability `1 - easy_replay_prob`, while prioritizing frontier prompts (p in [0.2, 0.8]).
      - SSR (Selective Sample Replay, VL-Rethinker arXiv:2504.08837): bounded cache storing
        the best verified correct completion per prompt to rescue future all-fail groups.
      - Atomic JSON persistence (`save`/`load`) for disconnect-resilient HF Hub resume.
    """

    def __init__(
        self,
        ema_alpha: float = 0.3,
        easy_replay_prob: float = 0.10,
        frontier_low: float = 0.2,
        frontier_high: float = 0.8,
        saturated_thresh: float = 0.95,
        min_obs_before_skip: int = 1,
        max_ssr_entries: int = 4096,
        seed: int = 42,
    ):
        self.ema_alpha = float(ema_alpha)
        self.easy_replay_prob = float(easy_replay_prob)
        self.frontier_low = float(frontier_low)
        self.frontier_high = float(frontier_high)
        self.saturated_thresh = float(saturated_thresh)
        self.min_obs_before_skip = max(1, int(min_obs_before_skip))
        self.max_ssr_entries = max(1, int(max_ssr_entries))
        self._rng = random.Random(seed)

        # prompt_id -> stats dict
        self.entries: Dict[str, Dict[str, Any]] = {}
        # prompt_id -> {"text": str, "reward": float} in LRU order
        self.ssr_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def update(
        self,
        prompt_id: str,
        rewards: Sequence[float],
        best_correct_text: Optional[str] = None,
        is_correct_flags: Optional[Sequence[bool]] = None,
    ) -> Dict[str, Any]:
        """Update per-prompt EMA difficulty statistics and optional SSR correct trace."""
        pid = str(prompt_id)
        r_list = [float(r) for r in rewards]
        n = len(r_list)
        if n == 0:
            return self.entries.get(pid, {})

        mean_r = sum(r_list) / n
        if n > 1:
            var_r = sum((r - mean_r) ** 2 for r in r_list) / n
            std_r = var_r ** 0.5
        else:
            std_r = 0.0

        if is_correct_flags is not None and len(is_correct_flags) == n:
            pass_rate = sum(1.0 for f in is_correct_flags if f) / n
        else:
            # Soft pass rate for continuous or binary rewards in [0, 1+]
            pass_rate = sum(1.0 for r in r_list if r >= 0.5) / n

        is_zero_var = std_r < 1e-6
        is_all_fail = (pass_rate <= 1e-6) and (max(r_list) <= 0.05)
        is_all_pass = pass_rate >= 0.999

        prev = self.entries.get(pid)
        if prev is None:
            entry = {
                "ema_pass_rate": float(pass_rate),
                "ema_reward": float(mean_r),
                "num_updates": 1,
                "total_rollouts": n,
                "consecutive_zero_var": 1 if is_zero_var else 0,
                "consecutive_all_fail": 1 if is_all_fail else 0,
                "consecutive_all_pass": 1 if is_all_pass else 0,
                "last_pass_rate": float(pass_rate),
                "last_std": float(std_r),
            }
        else:
            alpha = self.ema_alpha
            entry = {
                "ema_pass_rate": alpha * float(pass_rate) + (1.0 - alpha) * float(prev["ema_pass_rate"]),
                "ema_reward": alpha * float(mean_r) + (1.0 - alpha) * float(prev["ema_reward"]),
                "num_updates": int(prev["num_updates"]) + 1,
                "total_rollouts": int(prev["total_rollouts"]) + n,
                "consecutive_zero_var": (int(prev["consecutive_zero_var"]) + 1) if is_zero_var else 0,
                "consecutive_all_fail": (int(prev["consecutive_all_fail"]) + 1) if is_all_fail else 0,
                "consecutive_all_pass": (int(prev["consecutive_all_pass"]) + 1) if is_all_pass else 0,
                "last_pass_rate": float(pass_rate),
                "last_std": float(std_r),
            }
        self.entries[pid] = entry

        # Update bounded SSR cache with best verified correct completion
        if isinstance(best_correct_text, str) and best_correct_text.strip():
            best_r = max(r_list)
            existing = self.ssr_cache.get(pid)
            if existing is None or best_r >= float(existing.get("reward", -1e9)):
                self.ssr_cache[pid] = {
                    "text": best_correct_text.strip(),
                    "reward": float(best_r),
                }
                self.ssr_cache.move_to_end(pid)
                while len(self.ssr_cache) > self.max_ssr_entries:
                    self.ssr_cache.popitem(last=False)

        return entry

    def should_skip_or_weight(
        self,
        prompt_id: str,
        rng: Optional[random.Random] = None,
    ) -> Tuple[bool, float]:
        """
        Decide whether to skip a prompt pre-rollout (GRESO) and assign its relative weight.

        Returns:
          (should_skip: bool, weight: float)
            - Unseen or < min_obs_before_skip: (False, 1.0)
            - Saturated (ema_pass_rate >= saturated_thresh & consecutive_all_pass >= 1):
              skip with prob (1 - easy_replay_prob), else keep as anti-forgetting anchor (False, 1.0).
            - Frontier (ema_pass_rate in [frontier_low, frontier_high]): (False, 1.25)
            - Hard / all-fail: (False, 1.0) so LUFFY/SSR can rescue it.
        """
        pid = str(prompt_id)
        entry = self.entries.get(pid)
        if entry is None or int(entry.get("num_updates", 0)) < self.min_obs_before_skip:
            return False, 1.0

        ema_p = float(entry.get("ema_pass_rate", 0.5))
        consec_pass = int(entry.get("consecutive_all_pass", 0))
        gen = rng if rng is not None else self._rng

        if ema_p >= self.saturated_thresh and consec_pass >= 1:
            if gen.random() >= self.easy_replay_prob:
                return True, 0.0
            return False, 1.0

        if self.frontier_low <= ema_p <= self.frontier_high:
            return False, 1.25

        return False, 1.0

    def get_ssr_trace(self, prompt_id: str) -> Optional[str]:
        """Return cached best verified correct completion for prompt_id, if available."""
        pid = str(prompt_id)
        item = self.ssr_cache.get(pid)
        if item is None:
            return None
        self.ssr_cache.move_to_end(pid)
        text = item.get("text")
        return text if isinstance(text, str) and text.strip() else None

    def get_historical_baseline(self, prompt_id: str) -> Optional[float]:
        """Return historical EMA reward baseline for prompt_id, or None if unseen."""
        entry = self.entries.get(str(prompt_id))
        if entry is None:
            return None
        return float(entry.get("ema_reward", 0.0))

    def stats(self) -> Dict[str, float]:
        """Return summary statistics for logging and monitoring."""
        n = len(self.entries)
        if n == 0:
            return {
                "num_tracked": 0.0,
                "frontier_frac": 0.0,
                "saturated_frac": 0.0,
                "all_fail_frac": 0.0,
                "ssr_size": float(len(self.ssr_cache)),
                "mean_ema_pass_rate": 0.0,
            }

        frontier = 0
        saturated = 0
        all_fail = 0
        sum_p = 0.0
        for e in self.entries.values():
            p = float(e.get("ema_pass_rate", 0.0))
            sum_p += p
            if self.frontier_low <= p <= self.frontier_high:
                frontier += 1
            if p >= self.saturated_thresh:
                saturated += 1
            if p <= 0.05:
                all_fail += 1

        return {
            "num_tracked": float(n),
            "frontier_frac": frontier / n,
            "saturated_frac": saturated / n,
            "all_fail_frac": all_fail / n,
            "ssr_size": float(len(self.ssr_cache)),
            "mean_ema_pass_rate": sum_p / n,
        }

    def save(self, path: str) -> None:
        """Atomically persist DifficultyCache state to JSON for HF Hub resume."""
        if not path:
            return
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "version": 1,
            "config": {
                "ema_alpha": self.ema_alpha,
                "easy_replay_prob": self.easy_replay_prob,
                "frontier_low": self.frontier_low,
                "frontier_high": self.frontier_high,
                "saturated_thresh": self.saturated_thresh,
                "min_obs_before_skip": self.min_obs_before_skip,
                "max_ssr_entries": self.max_ssr_entries,
            },
            "entries": self.entries,
            "ssr_cache": list(self.ssr_cache.items()),
        }
        tmp_path = f"{path}.tmp.{os.getpid()}"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            os.replace(tmp_path, path)
        except Exception as exc:
            logger.warning("DifficultyCache.save(%s) failed: %s", path, exc)
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass

    def load(self, path: str) -> bool:
        """Load persisted DifficultyCache state from JSON if present."""
        if not path or not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            entries = payload.get("entries", {})
            if isinstance(entries, dict):
                self.entries = entries
            ssr_raw = payload.get("ssr_cache", [])
            self.ssr_cache = OrderedDict()
            if isinstance(ssr_raw, list):
                for item in ssr_raw[-self.max_ssr_entries :]:
                    if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[1], dict):
                        self.ssr_cache[str(item[0])] = item[1]
            elif isinstance(ssr_raw, dict):
                for k, v in list(ssr_raw.items())[-self.max_ssr_entries :]:
                    if isinstance(v, dict):
                        self.ssr_cache[str(k)] = v
            logger.info(
                "Loaded DifficultyCache from %s (%d prompts, %d SSR traces)",
                path,
                len(self.entries),
                len(self.ssr_cache),
            )
            return True
        except Exception as exc:
            logger.warning("DifficultyCache.load(%s) failed: %s", path, exc)
            return False
