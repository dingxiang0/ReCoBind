"""Training batches with verified anchors from the training split only."""
from __future__ import annotations

from collections import defaultdict
from math import ceil
from typing import Iterator

import numpy as np
import pandas as pd
from torch.utils.data import Sampler


class AnchoredPairBatchSampler(Sampler[list[int]]):
    """Group each positive with its within-split generated partners once/epoch.

    All examples appear exactly once. Negative anchors absent from this split
    fill otherwise incomplete batches; they receive BCE but no ranking loss.
    """

    def __init__(self, frame: pd.DataFrame, batch_size: int = 4, seed: int = 42,
                 allow_partial_anchors: bool = False):
        if batch_size != 4:
            raise ValueError("Matched-pair training requires batch_size=4")
        needed = {"Label", "negative_source", "anchor_positive_pair", "antigen_id", "antibody_id"}
        if not needed.issubset(frame):
            raise ValueError(f"Matched-pair sampler requires {sorted(needed - set(frame))}")
        self.seed = int(seed)
        self.epoch = 0
        self.allow_partial_anchors = bool(allow_partial_anchors)
        self.groups: list[list[int]] = []
        positives: dict[str, int] = {}
        negatives: dict[str, dict[str, int]] = defaultdict(dict)
        for i, row in enumerate(frame.itertuples(index=False)):
            key = str(getattr(row, "anchor_positive_pair"))
            if not key or key == "nan":
                raise ValueError("Training rows require a nonempty anchor_positive_pair")
            source = str(getattr(row, "negative_source"))
            if int(getattr(row, "Label")) == 1:
                if source != "observed_positive" or key in positives:
                    raise ValueError("Positive anchors must be unique observed positives")
                positives[key] = i
            else:
                if source not in {"antigen_controlled", "antibody_controlled", "random_shuffle"}:
                    raise ValueError(f"Unsupported generated negative source: {source}")
                if source in negatives[key]:
                    raise ValueError(f"Repeated {source} negative for a positive anchor")
                negatives[key][source] = i
        if not positives:
            raise ValueError("No observed positive anchors in training split")
        if self.allow_partial_anchors:
            filler = [index for key, entry in negatives.items() if key not in positives
                      for index in entry.values()]
        else:
            filler = [entry["antibody_controlled"] for key, entry in negatives.items()
                      if key not in positives and "antibody_controlled" in entry]
        for key, i in positives.items():
            pair = negatives.get(key, {})
            if not self.allow_partial_anchors and (
                "antigen_controlled" not in pair or "random_shuffle" not in pair
            ):
                raise ValueError("Each positive must have its within-split antigen-controlled and random negatives")
            pos = frame.iloc[i]
            group = [i]
            if "antigen_controlled" in pair:
                agneg = frame.iloc[pair["antigen_controlled"]]
                if agneg.antigen_id != pos.antigen_id or agneg.antibody_id == pos.antibody_id:
                    raise ValueError("Antigen-controlled partner does not share only the antigen")
                group.append(pair["antigen_controlled"])
            if "random_shuffle" in pair:
                group.append(pair["random_shuffle"])
            ab_index = pair.get("antibody_controlled")
            if ab_index is not None:
                abneg = frame.iloc[ab_index]
                if abneg.antibody_id != pos.antibody_id or abneg.antigen_id == pos.antigen_id:
                    raise ValueError("Antibody-controlled partner does not share only the antibody")
                group.append(ab_index)
            self.groups.append(group)
        extra = set(negatives) - set(positives)
        if not self.allow_partial_anchors and any(
            set(negatives[key]) != {"antibody_controlled"} for key in extra
        ):
            raise ValueError("Only unmatched antibody-controlled negatives may lack an in-split anchor")
        self.filler = filler
        all_indices = [index for group in self.groups for index in group] + filler
        if len(all_indices) != len(frame) or sorted(all_indices) != list(range(len(frame))):
            raise ValueError("Matched-pair sampler must cover every training row exactly once")
        if self.allow_partial_anchors:
            self.match_counts = {
                "positives": len(positives),
                **{source: sum(source in negatives.get(key, {}) for key in positives)
                   for source in ("antigen_controlled", "antibody_controlled", "random_shuffle")},
                "unmatched_negative_bce_only": len(filler),
            }
        else:
            self.match_counts = {
                "positives": len(positives),
                "antigen_controlled": len(positives),
                "antibody_controlled": sum(len(group) == 4 for group in self.groups),
                "unmatched_antibody_controlled_bce_only": len(filler),
            }
        self.overflow_batches = (
            max(0, ceil((len(filler) - sum(4 - len(group) for group in self.groups)) / 4))
            if self.allow_partial_anchors else 0
        )

    def __len__(self) -> int:
        return len(self.groups) + self.overflow_batches

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        order = rng.permutation(len(self.groups))
        filler = iter(rng.permutation(self.filler).tolist())
        for index in order:
            group = self.groups[int(index)].copy()
            while len(group) < 4:
                extra = next(filler, None)
                if extra is None:
                    break
                group.append(extra)
            yield group
        if self.allow_partial_anchors:
            while True:
                overflow = []
                for _ in range(4):
                    extra = next(filler, None)
                    if extra is None:
                        break
                    overflow.append(extra)
                if not overflow:
                    break
                yield overflow
        elif next(filler, None) is not None:
            raise RuntimeError("Unmatched negatives remained after filling batches")
