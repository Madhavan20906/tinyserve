import pytest

from tinyserve.kv.block_manager import BlockAllocator, BlockManager, OutOfBlocks


def test_allocator_refcounts():
    a = BlockAllocator(3)
    b0, b1 = a.allocate(), a.allocate()
    a.incref(b0)
    a.decref(b0)
    assert a.num_free == 1
    a.decref(b0)
    a.decref(b1)
    assert a.num_free == 3
    with pytest.raises(AssertionError):
        a.decref(b1)


def test_allocator_exhaustion():
    a = BlockAllocator(1)
    a.allocate()
    with pytest.raises(OutOfBlocks):
        a.allocate()


def test_append_grows_table_by_block():
    bm = BlockManager(10, block_size=4)
    assert bm.append_slots(1, 0, 5) == []
    assert len(bm.table(1)) == 2
    bm.append_slots(1, 5, 3)  # tokens 5..7 still fit in block 1
    assert len(bm.table(1)) == 2
    bm.append_slots(1, 8, 1)
    assert len(bm.table(1)) == 3
    bm.free(1)
    assert bm.gpu.num_free == 10
    bm.check_no_leaks()


def test_fork_shares_blocks_and_copy_on_write():
    bm = BlockManager(10, block_size=4)
    bm.append_slots(1, 0, 6)  # 2 blocks, second one half full
    bm.fork(1, 2)
    t1, t2 = bm.table(1), bm.table(2)
    assert t1 == t2 and all(bm.gpu.ref_counts[b] == 2 for b in t1)
    assert bm.blocks_needed(2, 6, 1) == 1  # writing into the shared partial block needs a copy
    copies = bm.append_slots(2, 6, 1)
    assert len(copies) == 1 and copies[0][0] == t1[1]
    assert bm.table(2)[0] == t1[0]  # full prefix block stays shared
    assert bm.table(2)[1] != t1[1]
    assert bm.gpu.ref_counts[t1[0]] == 2 and bm.gpu.ref_counts[t1[1]] == 1
    # The parent now owns its partial block alone: no copy needed.
    assert bm.append_slots(1, 6, 1) == []
    bm.check_no_leaks()
    bm.free(1)
    bm.free(2)
    assert bm.gpu.num_free == 10


def test_swap_roundtrip():
    bm = BlockManager(4, block_size=4, num_cpu_blocks=4)
    bm.append_slots(1, 0, 12)
    assert bm.can_swap_out(1)
    out = bm.swap_out(1)
    assert len(out) == 3 and bm.gpu.num_free == 4 and bm.cpu.num_free == 1
    assert bm.can_swap_in(1, 12, 1)
    back = bm.swap_in(1)
    assert [c for c, _ in back] == [c for _, c in out]
    assert bm.cpu.num_free == 4
    bm.check_no_leaks()


def test_trim_releases_blocks():
    bm = BlockManager(8, block_size=4)
    bm.append_slots(1, 0, 13)
    bm.trim(1, 5)
    assert len(bm.table(1)) == 2 and bm.gpu.num_free == 6
