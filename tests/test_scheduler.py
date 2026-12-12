"""Scheduler invariants: no leaked blocks, no starved requests, correct output under preemption."""

import pytest

from tinyserve.engine.sequence import SamplingParams

from conftest import make_engine, random_prompts

PARAMS = SamplingParams(max_tokens=24, ignore_eos=True)


def run_all(eng, prompts, params=PARAMS, max_steps=10_000):
    ids = [eng.add_request(p, params) for p in prompts]
    final = {}
    steps = 0
    while eng.has_unfinished():
        steps += 1
        assert steps < max_steps, "requests starved"
        for out in eng.step():
            if out.finished:
                final[out.request_id] = out
        eng.block_manager.check_no_leaks()
    return [final[i] for i in ids], steps


@pytest.fixture(scope="module")
def reference(tiny_qwen):
    _, model, cfg, _ = tiny_qwen
    eng = make_engine(model, cfg)
    prompts = random_prompts(12, seed=7, lo=5, hi=60)
    outs, _ = run_all(eng, prompts)
    return prompts, [o.outputs[0] for o in outs]


@pytest.mark.parametrize("mode", ["recompute", "swap"])
def test_correct_under_preemption(tiny_qwen, reference, mode):
    _, model, cfg, _ = tiny_qwen
    prompts, ref = reference
    # 24 blocks x 4 tokens = 96 slots for 12 sequences of up to ~84 tokens: heavy preemption.
    eng = make_engine(model, cfg, num_gpu_blocks=24, num_cpu_blocks=64 if mode == "swap" else 0,
                      preemption_mode=mode, max_model_len=96, max_num_batched_tokens=32)
    outs, _ = run_all(eng, prompts)
    assert eng.scheduler.num_preemptions > 0
    assert [o.outputs[0] for o in outs] == ref
    assert eng.block_manager.gpu.num_free == 24
    assert eng.block_manager.cpu.num_free == eng.cfg.num_cpu_blocks


def test_chunked_prefill_respects_budget(tiny_qwen, reference):
    _, model, cfg, _ = tiny_qwen
    prompts, ref = reference
    eng = make_engine(model, cfg, max_num_batched_tokens=16)
    for p in prompts:
        eng.add_request(p, PARAMS)
    while eng.has_unfinished():
        sched = eng.scheduler.schedule()
        assert sched.num_tokens <= 16
        # Run the rest of the step by hand so the budget can be checked on every schedule.
        eng._run_cache_ops(sched)
        from tinyserve.engine.model_runner import SeqInput
        inputs = []
        for seq, n in sched.scheduled:
            s = seq.num_computed_tokens
            inputs.append(SeqInput(seq.tokens_slice(s, s + n), s, eng.block_manager.table(seq.id),
                                   1 if s + n == seq.num_tokens else 0))
        logits = eng.runner.execute(inputs)
        for (seq, n), lg in zip(sched.scheduled, logits):
            seq.num_computed_tokens += n
            if lg is not None:
                tok = int(lg[0].argmax())
                seq.append_token(tok)
                eng._check_stop(seq, tok)
    eng.block_manager.check_no_leaks()


def test_continuous_batching_admits_while_running(tiny_qwen):
    _, model, cfg, _ = tiny_qwen
    eng = make_engine(model, cfg, max_num_seqs=4)
    eng.add_request(random_prompts(1)[0], SamplingParams(max_tokens=30, ignore_eos=True))
    eng.step()
    eng.add_request(random_prompts(1, seed=1)[0], SamplingParams(max_tokens=5, ignore_eos=True))
    sched = eng.scheduler.schedule()
    assert len(sched.scheduled) == 2  # the new request joins mid-flight


def test_static_batching_waits_for_batch(tiny_qwen):
    from tinyserve.config import EngineConfig
    from tinyserve.engine.llm_engine import LLMEngine
    from tinyserve.tokenizer import ByteTokenizer
    import torch

    _, model, cfg, _ = tiny_qwen
    eng = LLMEngine(model, cfg, EngineConfig.naive(max_num_seqs=2, max_model_len=128), ByteTokenizer(),
                    "cpu", torch.float32)
    for i in range(3):
        eng.add_request(random_prompts(1, seed=i)[0], SamplingParams(max_tokens=4 + 20 * (i == 0),
                                                                    ignore_eos=True))
    eng.step()
    assert len(eng.scheduler.running) == 2 and len(eng.scheduler.waiting) == 1
    while len(eng.scheduler.running) == 2:
        eng.step()
    # One request of the batch finished, but the third must wait for the whole batch.
    while eng.scheduler.running:
        assert len(eng.scheduler.waiting) == 1
        eng.step()
    eng.step()
    assert not eng.scheduler.waiting


def test_naive_engine_matches_paged(tiny_qwen, reference):
    from tinyserve.config import EngineConfig
    from tinyserve.engine.llm_engine import LLMEngine
    from tinyserve.tokenizer import ByteTokenizer
    import torch

    _, model, cfg, _ = tiny_qwen
    prompts, ref = reference
    eng = LLMEngine(model, cfg, EngineConfig.naive(max_num_seqs=5, max_model_len=128), ByteTokenizer(),
                    "cpu", torch.float32)
    outs, _ = run_all(eng, prompts)
    assert [o.outputs[0] for o in outs] == ref


def test_parallel_sampling_shares_prefix(tiny_qwen):
    _, model, cfg, _ = tiny_qwen
    eng = make_engine(model, cfg)
    prompt = random_prompts(1, seed=5, lo=30, hi=31)[0]
    rid = eng.add_request(prompt, SamplingParams(max_tokens=12, n=4, temperature=1.0, ignore_eos=True))
    while len(eng.requests[rid].seqs) < 4:
        eng.step()
    tables = [eng.block_manager.table(s.id) for s in eng.requests[rid].seqs]
    full_prompt_blocks = len(prompt) // eng.cfg.block_size
    for t in tables[1:]:
        assert t[:full_prompt_blocks] == tables[0][:full_prompt_blocks]
    shared = tables[0][0]
    assert eng.block_manager.gpu.ref_counts[shared] == 4
    while eng.has_unfinished():
        eng.step()
        eng.block_manager.check_no_leaks()
    assert eng.block_manager.gpu.num_free == eng.runner.num_gpu_blocks
    assert all(len(s.output_token_ids) == 12 for s in eng.requests[rid].seqs)


def test_abort_frees_blocks(tiny_qwen):
    _, model, cfg, _ = tiny_qwen
    eng = make_engine(model, cfg)
    rid = eng.add_request(random_prompts(1)[0], SamplingParams(max_tokens=50, ignore_eos=True))
    eng.step()
    eng.step()
    eng.abort(rid)
    assert not eng.has_unfinished()
    assert eng.block_manager.gpu.num_free == eng.runner.num_gpu_blocks
