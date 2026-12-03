
from __future__ import annotations

import os
import re
import numpy as np


def merge_consecutive(indices):

    if not indices:
        return []
    indices = sorted(indices)
    events = []
    start = prev = indices[0]
    for x in indices[1:]:
        if x == prev + 1:
            prev = x
        else:
            events.append((start, prev))
            start = prev = x
    events.append((start, prev))
    return events


class EventRule:


    def __init__(self, source_class: str, merge_gap_seconds: float, merged_label: str):
        self.source_class = source_class
        self.merge_gap_seconds = merge_gap_seconds
        self.merged_label = merged_label

    def __repr__(self):
        return f"EventRule({self.source_class!r} gap<{self.merge_gap_seconds}s -> {self.merged_label!r})"


def _fmt_time(seconds: float) -> str:

    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m}min{sec}s"
    if m > 0:
        return f"{m}min{sec}s" if sec else f"{m}min"
    return f"{sec}s"


class EventAnalyzer:


    def __init__(self, results, class_names: dict, segment_duration: float,
                 rules: list[EventRule] | None = None):



        self.results = results
        self.class_names = class_names
        self.duration = float(segment_duration)
        self.rules = rules or []


    def _box_intervals(self, class_id: int):
        intervals = []
        for res in self.results:
            filename = os.path.basename(res.path)


            m = re.search(r'mel_\d+_(\d+)s', filename)
            if m:
                t0 = float(m.group(1))
            else:
                m2 = re.search(r'mel_(\d+)', filename)
                if not m2:
                    continue
                t0 = (int(m2.group(1)) - 1) * self.duration
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            try:
                cls = np.asarray(boxes.cls.cpu().numpy())
                xyxy = np.asarray(boxes.xyxyn.cpu().numpy())
            except Exception:
                continue
            for c, xy in zip(cls, xyxy):
                if int(c) != class_id:
                    continue
                x1, x2 = float(xy[0]), float(xy[2])
                intervals.append((t0 + x1 * self.duration, t0 + x2 * self.duration))
        intervals.sort()
        return intervals

    @staticmethod
    def _merge_overlap(intervals):

        if not intervals:
            return []
        merged = []
        cs, ce = intervals[0]
        for s, e in intervals[1:]:
            if s <= ce:
                ce = max(ce, e)
            else:
                merged.append((cs, ce))
                cs, ce = s, e
        merged.append((cs, ce))
        return merged

    @staticmethod
    def _merge_gap(intervals, gap_threshold):

        if not intervals:
            return []
        merged = []
        cs, ce = intervals[0]
        for s, e in intervals[1:]:
            if s - ce < gap_threshold:
                ce = max(ce, e)
            else:
                merged.append((cs, ce))
                cs, ce = s, e
        merged.append((cs, ce))
        return merged


    def analyze(self) -> str:
        lines = ["====== 音频事件识别统计报告 ======"]
        lines.append(f"单张图片时长: {self.duration:.1f} 秒")
        if self.rules:
            lines.append("生效规则:")
            for r in self.rules:
                lines.append(f"  · {r.source_class} 间隔 > {r.merge_gap_seconds:g}s → 记为一次[{r.merged_label}]")
        lines.append("")

        any_event = False
        for class_id, cls_name in sorted(self.class_names.items()):
            intervals = self._box_intervals(class_id)
            if not intervals:
                continue
            any_event = True
            chews = self._merge_overlap(intervals)
            matching = [r for r in self.rules if r.source_class == cls_name]
            threshold = matching[0].merge_gap_seconds if matching else None
            swallow_label = matching[0].merged_label if matching else "吞咽"

            n_chews = len(chews)
            n_swallows = 0
            runs = []
            cur_run = 1
            for i in range(1, n_chews):
                gap = chews[i][0] - chews[i - 1][1]
                if threshold is not None and gap > threshold:
                    n_swallows += 1
                    runs.append(cur_run)
                    cur_run = 1
                else:
                    cur_run += 1
            runs.append(cur_run)

            max_run = max(runs) if runs else 0
            min_run = min(runs) if runs else 0
            avg_per_swallow = n_chews / max(1, n_swallows)
            total_chew_dur = sum(e - s for s, e in chews)

            lines.append(f"--- 类别: [{cls_name}] ---")
            lines.append(f"  咀嚼次数: {n_chews} 次")
            lines.append(f"  {swallow_label}次数: {n_swallows} 次")
            lines.append(f"  最多连续咀嚼: {max_run} 次")
            lines.append(f"  最少连续咀嚼: {min_run} 次")
            lines.append(f"  平均每次{swallow_label}需要咀嚼: {avg_per_swallow:.1f} 次")
            lines.append(f"  累计咀嚼时长: {_fmt_time(total_chew_dur)}")
            lines.append("")

        if not any_event:
            lines.append("未检测到任何目标事件。")
        return "\n".join(lines)
