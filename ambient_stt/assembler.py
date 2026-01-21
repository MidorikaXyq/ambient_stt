from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List


@dataclass
class GlobalSegment:
    speaker: str
    abs_start: float
    abs_end: float
    text: str
    segment_id: Optional[str] = None


@dataclass
class _Staged:
    seg: GlobalSegment
    # segment 在“当前 chunk”中的相对位置（秒），用于判断 danger head/tail
    rel_start: float
    rel_end: float
    # 该段最后一次出现在哪个 chunk（索引），用于超时 flush
    last_chunk_idx: int
    # 标记是否处在 tail 危险区（用于续接）
    is_tail: bool


class BoundaryCommitter:
    """
    严格处理固定时间切块导致的“半句截断”：
    - 定义 danger head / danger tail 区域：边界附近的 segment 不直接 commit，先暂存
    - 若新 chunk 的 head 出现续接片段，合并到上一段 tail
    - 采用两层 flush：
        (1) 新 chunk 出现非-head 片段，说明不存在“边界续接”，可 flush 前一 chunk 的暂存
        (2) 超过 1 个 chunk 未被续接，强制 flush（避免永远不输出）
    - 保留 overlap 去重：abs_end <= last_committed_end + epsilon 视为重复丢弃
    """

    def __init__(
        self,
        chunk_seconds: float,
        danger_head: float = 0.30,
        danger_tail: float = 1.00,
        epsilon: float = 0.25,
        merge_gap: float = 0.60,
        flush_lag_chunks: int = 1,
    ):
        self.chunk_seconds = float(chunk_seconds)
        self.danger_head = float(danger_head)
        self.danger_tail = float(danger_tail)
        self.epsilon = float(epsilon)
        self.merge_gap = float(merge_gap)
        self.flush_lag_chunks = int(flush_lag_chunks)

        self._last_committed_end: float = -1e9
        self._chunk_idx: int = -1
        self._cur_chunk_abs_start: float = 0.0
        self._seen_nonhead_in_cur_chunk: bool = False

        # staging：只存边界附近的少量段
        self._staging: List[_Staged] = []

    # ---------- chunk lifecycle ----------

    def start_new_chunk(self, chunk_abs_start: float) -> List[GlobalSegment]:
        """
        在开始处理一个新 chunk 前调用。
        返回：由于超时需要强制 flush 的已提交 segments。
        """
        self._chunk_idx += 1
        self._cur_chunk_abs_start = float(chunk_abs_start)
        self._seen_nonhead_in_cur_chunk = False

        # 超时 flush：比当前 chunk 早 >= (flush_lag_chunks + 1) 的暂存段必须提交（避免永不输出）
        return self._flush_timeout_staging()

    def finalize(self) -> List[GlobalSegment]:
        """结束时调用：把 staging 里剩余的都提交（按时间序）。"""
        out = []
        # 先按 abs_start 排序，保证输出顺序一致
        self._staging.sort(key=lambda x: x.seg.abs_start)
        for st in self._staging:
            c = self._commit(st.seg)
            if c is not None:
                out.append(c)
        self._staging.clear()
        return out

    # ---------- ingest segments ----------

    def ingest_segment(
        self,
        speaker: str,
        rel_start: float,
        rel_end: float,
        text: str,
        segment_id: Optional[str] = None,
    ) -> List[GlobalSegment]:
        """
        输入：当前 chunk 内的 diarized segment（相对时间 rel_*），输出：本次可 commit 的 segments。
        """
        rel_start = float(rel_start)
        rel_end = float(rel_end)
        abs_start = self._cur_chunk_abs_start + rel_start
        abs_end = self._cur_chunk_abs_start + rel_end

        seg = GlobalSegment(
            speaker=speaker,
            abs_start=abs_start,
            abs_end=abs_end,
            text=(text or "").strip(),
            segment_id=segment_id,
        )

        out: List[GlobalSegment] = []
        if not seg.text:
            return out

        # overlap 去重：若完全落在已提交范围内，直接丢弃
        if seg.abs_end <= self._last_committed_end + self.epsilon:
            return out

        is_head = rel_start < self.danger_head
        is_tail = rel_end > (self.chunk_seconds - self.danger_tail)

        # 一旦看到非-head segment，说明本 chunk 里的语音开始点不在边界附近
        # 那么上一 chunk 的尾部暂存段基本不可能有“边界续接”，可 flush
        if not is_head and not self._seen_nonhead_in_cur_chunk:
            self._seen_nonhead_in_cur_chunk = True
            out.extend(self._flush_prev_chunk_staging())

        if is_head:
            # head 片段可能是“续接”，尝试与 staging 里最近的 tail 合并
            merged = self._try_merge_into_recent_tail(seg, rel_start, rel_end, is_tail)
            if merged is not None:
                # merge 成功后不立即 commit（因为 merged 仍可能位于当前 chunk head 或 tail）
                return out

        if (not is_head) and (not is_tail):
            # 完全落在安全区：立即提交
            c = self._commit(seg)
            if c is not None:
                out.append(c)
            return out

        # 落在危险区：暂存
        self._stage(seg, rel_start, rel_end, is_tail)
        return out

    # ---------- internal helpers ----------

    def _commit(self, seg: GlobalSegment) -> Optional[GlobalSegment]:
        # 再次去重（防止 staging flush 时重复）
        if seg.abs_end <= self._last_committed_end + self.epsilon:
            return None
        self._last_committed_end = max(self._last_committed_end, seg.abs_end)
        return seg

    def _stage(self, seg: GlobalSegment, rel_start: float, rel_end: float, is_tail: bool):
        self._staging.append(
            _Staged(
                seg=seg,
                rel_start=rel_start,
                rel_end=rel_end,
                last_chunk_idx=self._chunk_idx,
                is_tail=is_tail,
            )
        )

    def _try_merge_into_recent_tail(
        self,
        head_seg: GlobalSegment,
        head_rel_start: float,
        head_rel_end: float,
        head_is_tail: bool,
    ) -> Optional[GlobalSegment]:
        """
        head 片段续接合并：找 staging 中最近的 tail（同 speaker，时间连续/重叠），合并文本与时间。
        """
        # 只考虑最近的一段 tail（按绝对结束时间倒序找）
        tail_candidate_idx = None
        for i in range(len(self._staging) - 1, -1, -1):
            st = self._staging[i]
            if not st.is_tail:
                continue
            if st.seg.speaker != head_seg.speaker:
                continue

            # 时间连续/轻微重叠都允许：head_start <= tail_end + merge_gap
            if head_seg.abs_start <= st.seg.abs_end + self.merge_gap:
                tail_candidate_idx = i
                break

        if tail_candidate_idx is None:
            return None

        st = self._staging[tail_candidate_idx]

        # 文本拼接：中英文都能用的保守策略
        merged_text = self._join_text(st.seg.text, head_seg.text)

        st.seg.abs_end = max(st.seg.abs_end, head_seg.abs_end)
        st.seg.text = merged_text
        st.last_chunk_idx = self._chunk_idx
        st.is_tail = head_is_tail  # 如果 head 本身落在 tail 危险区，合并后仍视为 tail
        # 注意：合并后的 rel_* 已经不太有意义，这里保留 tail 的 rel_start，更新 rel_end
        st.rel_end = head_rel_end

        return st.seg

    @staticmethod
    def _join_text(a: str, b: str) -> str:
        if not a:
            return b
        if not b:
            return a
        # 如果 a 末尾或 b 开头是中日韩等，不强加空格；否则加空格更自然
        a_last = a[-1]
        b_first = b[0]
        needs_space = (a_last.isascii() and b_first.isascii() and a_last not in " \n\t" and b_first not in " \n\t")
        return a + (" " if needs_space else "") + b

    def _flush_prev_chunk_staging(self) -> List[GlobalSegment]:
        """
        当当前 chunk 出现 non-head segment 时，flush 上一个 chunk 的 staging（给了 head 续接机会后）。
        """
        out: List[GlobalSegment] = []
        keep: List[_Staged] = []
        prev_idx = self._chunk_idx - 1

        # 只 flush last_chunk_idx <= prev_idx 的段（也就是来自上一 chunk 或更早）
        # 但更早的通常已被 timeout flush，留在这里只是保险
        for st in self._staging:
            if st.last_chunk_idx <= prev_idx:
                c = self._commit(st.seg)
                if c is not None:
                    out.append(c)
            else:
                keep.append(st)

        self._staging = keep
        # 保证顺序
        out.sort(key=lambda s: s.abs_start)
        return out

    def _flush_timeout_staging(self) -> List[GlobalSegment]:
        """
        超时 flush：如果某段 staging 比当前 chunk 早太多 chunk 且一直没被续接，就强制提交。
        """
        out: List[GlobalSegment] = []
        keep: List[_Staged] = []
        # 例如 flush_lag_chunks=1：到了 chunk i，chunk i-2 及更早的必须 flush
        timeout_idx = self._chunk_idx - (self.flush_lag_chunks + 1)

        for st in self._staging:
            if st.last_chunk_idx <= timeout_idx:
                c = self._commit(st.seg)
                if c is not None:
                    out.append(c)
            else:
                keep.append(st)

        self._staging = keep
        out.sort(key=lambda s: s.abs_start)
        return out
