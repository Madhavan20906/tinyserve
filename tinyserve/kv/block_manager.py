"""Block allocation for the paged KV cache.

A sequence's KV cache is a list of fixed-size blocks (its block table). Blocks are
reference counted so that sequences forked from the same prompt (parallel sampling)
share their prefix; the first write into a shared block triggers copy-on-write.
"""

from __future__ import annotations

from collections import deque


class OutOfBlocks(RuntimeError):
    pass


class BlockAllocator:
    def __init__(self, num_blocks: int) -> None:
        self.num_blocks = num_blocks
        self.ref_counts = [0] * num_blocks
        self._free: deque[int] = deque(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self._free)

    def allocate(self) -> int:
        if not self._free:
            raise OutOfBlocks("no free KV blocks")
        b = self._free.popleft()
        assert self.ref_counts[b] == 0
        self.ref_counts[b] = 1
        return b

    def incref(self, b: int) -> None:
        assert self.ref_counts[b] > 0, f"incref on free block {b}"
        self.ref_counts[b] += 1

    def decref(self, b: int) -> None:
        assert self.ref_counts[b] > 0, f"double free of block {b}"
        self.ref_counts[b] -= 1
        if self.ref_counts[b] == 0:
            self._free.append(b)


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


class BlockManager:
    """Owns the block tables of all sequences, on the accelerator and in CPU swap space."""

    def __init__(self, num_gpu_blocks: int, block_size: int, num_cpu_blocks: int = 0,
                 watermark: float = 0.0) -> None:
        self.block_size = block_size
        self.gpu = BlockAllocator(num_gpu_blocks)
        self.cpu = BlockAllocator(num_cpu_blocks)
        self.watermark_blocks = int(watermark * num_gpu_blocks)
        self.tables: dict[int, list[int]] = {}
        self.cpu_tables: dict[int, list[int]] = {}

    # ---- queries -------------------------------------------------------------------
    def table(self, seq_id: int) -> list[int]:
        return self.tables.get(seq_id, [])

    def _cow_needed(self, seq_id: int, num_computed: int) -> bool:
        table = self.tables.get(seq_id)
        if not table:
            return False
        idx = num_computed // self.block_size
        return idx < len(table) and self.gpu.ref_counts[table[idx]] > 1

    def blocks_needed(self, seq_id: int, num_computed: int, n: int) -> int:
        have = len(self.tables.get(seq_id, []))
        need = max(0, cdiv(num_computed + n, self.block_size) - have)
        return need + int(self._cow_needed(seq_id, num_computed))

    def can_append(self, seq_id: int, num_computed: int, n: int, use_watermark: bool = False) -> bool:
        reserve = self.watermark_blocks if use_watermark else 0
        return self.blocks_needed(seq_id, num_computed, n) <= self.gpu.num_free - reserve

    # ---- mutation ------------------------------------------------------------------
    def append_slots(self, seq_id: int, num_computed: int, n: int) -> list[tuple[int, int]]:
        """Make room for tokens [num_computed, num_computed + n). Returns CoW copies (src, dst)."""
        table = self.tables.setdefault(seq_id, [])
        copies = []
        idx = num_computed // self.block_size
        if idx < len(table) and self.gpu.ref_counts[table[idx]] > 1:
            old = table[idx]
            new = self.gpu.allocate()
            copies.append((old, new))
            self.gpu.decref(old)
            table[idx] = new
        while len(table) < cdiv(num_computed + n, self.block_size):
            table.append(self.gpu.allocate())
        return copies

    def fork(self, parent_id: int, child_id: int) -> None:
        table = list(self.tables[parent_id])
        for b in table:
            self.gpu.incref(b)
        self.tables[child_id] = table

    def free(self, seq_id: int) -> None:
        for b in self.tables.pop(seq_id, []):
            self.gpu.decref(b)
        for b in self.cpu_tables.pop(seq_id, []):
            self.cpu.decref(b)

    def trim(self, seq_id: int, num_tokens: int) -> None:
        """Release blocks past `num_tokens` (used to roll back rejected speculative tokens)."""
        table = self.tables.get(seq_id)
        if table is None:
            return
        keep = cdiv(num_tokens, self.block_size)
        while len(table) > keep:
            self.gpu.decref(table.pop())

    def can_swap_out(self, seq_id: int) -> bool:
        return len(self.tables.get(seq_id, [])) <= self.cpu.num_free

    def swap_out(self, seq_id: int) -> list[tuple[int, int]]:
        mapping = []
        cpu_table = []
        for b in self.tables.pop(seq_id, []):
            c = self.cpu.allocate()
            mapping.append((b, c))
            cpu_table.append(c)
            self.gpu.decref(b)
        self.cpu_tables[seq_id] = cpu_table
        return mapping

    def can_swap_in(self, seq_id: int, num_computed: int, n: int) -> bool:
        have = len(self.cpu_tables.get(seq_id, []))
        need = max(have, cdiv(num_computed + n, self.block_size))
        return need <= self.gpu.num_free - self.watermark_blocks

    def swap_in(self, seq_id: int) -> list[tuple[int, int]]:
        mapping = []
        table = []
        for c in self.cpu_tables.pop(seq_id, []):
            b = self.gpu.allocate()
            mapping.append((c, b))
            table.append(b)
            self.cpu.decref(c)
        self.tables[seq_id] = table
        return mapping

    # ---- accounting ----------------------------------------------------------------
    def check_no_leaks(self) -> None:
        """Every allocated block must be referenced exactly ref_count times by the tables."""
        for alloc, tables in ((self.gpu, self.tables), (self.cpu, self.cpu_tables)):
            counts = [0] * alloc.num_blocks
            for t in tables.values():
                for b in t:
                    counts[b] += 1
            assert counts == alloc.ref_counts, "block reference counts do not match block tables"
            assert alloc.num_free == sum(1 for c in counts if c == 0), "free list out of sync"
