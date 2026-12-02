"""Whole-span flow correctness, packing isolation and HF integration."""

from pathlib import Path

import pytest
import torch
from legacy_fixture import make_record
from test_model import single_band_config as single_band_config

from astropt3 import AstroPT3Config, AstroPT3Model
from astropt3.data.packing import ObjectSequencer, PackedCollator
from astropt3.flows import (
    COMPILE_FLOWS_ENV,
    FlowCoupling,
    FlowTransformerBlock,
    JetFormerFlow,
    flow_object_ids,
)
from astropt3.generation import generate, reconstruct

RECIPES = Path(__file__).resolve().parents[1] / "configs/nanotron"


def small_flow(**kwargs):
    return JetFormerFlow(
        dim=4, steps=2, hidden_dim=8, depth=1, num_heads=2,
        pos_type="continuous", **kwargs,
    )


def activate(flow):
    with torch.no_grad():
        for block in flow.blocks:
            block.out_proj.weight.normal_(std=0.08)
            block.out_proj.bias.normal_(std=0.02)
    return flow


def test_transformer_matches_torch_encoder_layer():
    torch.manual_seed(1)
    block = FlowTransformerBlock(8, 2).eval()
    reference = torch.nn.TransformerEncoderLayer(
        8, 2, 32, dropout=0, activation="gelu", batch_first=True, norm_first=True,
    ).eval()
    state = block.state_dict()
    reference.load_state_dict({
        "self_attn.in_proj_weight": state["qkv.weight"],
        "self_attn.in_proj_bias": state["qkv.bias"],
        "self_attn.out_proj.weight": state["attn_out.weight"],
        "self_attn.out_proj.bias": state["attn_out.bias"],
        **{key: value for key, value in state.items() if key.startswith(("norm", "linear"))},
    })
    x = torch.randn(2, 3, 8)
    valid = torch.tensor([[True, True, True], [True, True, False]])
    torch.testing.assert_close(
        block(x, valid[:, None, None, :]),
        reference(x, src_key_padding_mask=~valid), atol=2e-6, rtol=2e-6,
    )


@pytest.mark.parametrize("pos_type", ["index", "continuous"])
def test_roundtrip_and_logdet_with_ragged_objects(pos_type):
    torch.manual_seed(2)
    flow = activate(JetFormerFlow(6, 3, 12, 2, 3, pos_type, 8)).double().eval()
    values = torch.randn(5, 6, dtype=torch.float64)
    ids = torch.tensor([0, 0, 1, 1, 1])
    pos = torch.tensor([0, 1, 0, 1, 2])
    if pos_type == "continuous":
        pos = pos.double().unsqueeze(-1) / 10
    z, ld = flow(values, pos, ids)
    recovered, inverse_ld = flow(z, pos, ids, reverse=True)
    torch.testing.assert_close(recovered, values, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(ld, -inverse_ld, atol=1e-9, rtol=1e-9)


def test_logdet_matches_full_cross_token_jacobian():
    torch.manual_seed(3)
    flow = activate(small_flow(compile_couplings=False)).double().eval()
    values = torch.randn(2, 4, dtype=torch.float64)
    pos = torch.tensor([[0.1], [0.3]], dtype=torch.float64)
    ids = torch.zeros(2, dtype=torch.long)
    _, ld = flow(values, pos, ids)
    jacobian = torch.autograd.functional.jacobian(
        lambda flat: flow(flat.reshape(2, 4), pos, ids)[0].reshape(-1),
        values.reshape(-1),
    )
    _, expected = torch.linalg.slogdet(jacobian)
    torch.testing.assert_close(ld.sum(), expected, atol=1e-9, rtol=1e-9)


def test_cross_patch_context_but_no_cross_object_context_or_padding_effect():
    torch.manual_seed(4)
    flow = activate(small_flow()).double().eval()
    values = torch.randn(5, 4, dtype=torch.float64)
    ids = torch.tensor([0, 0, 1, 1, 1])
    pos = torch.arange(5, dtype=torch.float64).unsqueeze(-1)
    z, ld = flow(values, pos, ids)
    changed = values.clone()
    changed[1] += 3
    altered, altered_ld = flow(changed, pos, ids)
    assert not torch.allclose(z[0], altered[0])
    torch.testing.assert_close(z[2:], altered[2:], atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(ld[2:], altered_ld[2:], atol=1e-12, rtol=1e-12)
    separate, separate_ld = flow(values[:2], pos[:2], ids[:2])
    torch.testing.assert_close(z[:2], separate, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(ld[:2], separate_ld, atol=1e-12, rtol=1e-12)


def test_checkpointed_backward_matches_eager(monkeypatch):
    import astropt3.flows as flows_mod

    torch.manual_seed(5)
    checkpointed = activate(small_flow()).train()
    eager = small_flow(checkpoint_couplings=False).train()
    eager.load_state_dict(checkpointed.state_dict())
    x = torch.randn(5, 4)
    pos = torch.randn(5, 1)
    ids = torch.tensor([0, 0, 1, 1, 1])

    calls = 0
    orig_checkpoint = flows_mod.checkpoint

    def counting_checkpoint(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_checkpoint(*args, **kwargs)

    monkeypatch.setattr(flows_mod, "checkpoint", counting_checkpoint)
    z_c, ld_c = checkpointed(x, pos, ids)
    (z_c.square().mean() - ld_c.mean()).backward()
    assert calls == len(checkpointed.blocks)

    calls = 0
    z_e, ld_e = eager(x, pos, ids)
    (z_e.square().mean() - ld_e.mean()).backward()
    assert calls == 0

    assert torch.equal(z_c, z_e)
    assert torch.equal(ld_c, ld_e)
    for left, right in zip(checkpointed.parameters(), eager.parameters(), strict=True):
        assert left.grad is not None and right.grad is not None
        torch.testing.assert_close(left.grad, right.grad, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("bad_ids", [[0, 1, 0, 1], [1, 1, 0, 0]])
def test_rejects_non_monotonic_object_ids(bad_ids):
    flow = small_flow().eval()
    with pytest.raises(ValueError, match="packed row-major order"):
        flow(torch.randn(4, 4), torch.randn(4, 1), torch.tensor(bad_ids))


def test_empty_modality_connects_all_parameters():
    flow = small_flow().train()
    z, ld = flow(torch.empty(0, 4), torch.empty(0, 1), torch.empty(0, dtype=torch.long))
    (z.sum() + ld.sum()).backward()
    assert all(p.grad is not None and not p.grad.any() for p in flow.parameters())


def test_permutations_are_exact_reconstructible_derived_buffers():
    flow = JetFormerFlow(320, steps=2, hidden_dim=8, depth=1, num_heads=2).bfloat16().eval()
    for block in flow.blocks:
        permutation = block.get_buffer("permutation")
        assert permutation.dtype == torch.int64
        torch.testing.assert_close(permutation.sort().values, torch.arange(320))
        torch.testing.assert_close(permutation[block.get_buffer("inverse_permutation")], torch.arange(320))
    assert not any("permutation" in key for key in flow.state_dict())
    torch.manual_seed(12345)
    restored = JetFormerFlow(320, steps=2, hidden_dim=8, depth=1, num_heads=2).bfloat16().eval()
    restored.load_state_dict(flow.state_dict(), strict=True)
    x = torch.randn(3, 320).bfloat16()
    pos = torch.arange(3)
    ids = torch.zeros(3, dtype=torch.long)
    z, ld = flow(x, pos, ids)
    torch.testing.assert_close(z, restored(x, pos, ids)[0], atol=0, rtol=0)
    torch.testing.assert_close(ld, torch.zeros(3), atol=0, rtol=0)
    torch.testing.assert_close(flow(z, pos, ids, reverse=True)[0], x.float(), atol=0, rtol=0)


def test_packed_object_ids_do_not_merge_adjacent_rows():
    positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3], [0, 1, 2, 3, 0, 0, 0]])
    mask = torch.tensor([[0, 1, 1, 0, 1, 1, 0], [0, 1, 1, 0, 0, 0, 0]], dtype=torch.bool)
    ids = flow_object_ids(positions, mask)
    assert ids.tolist() == [1, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError, match="position_ids"):
        flow_object_ids(None, mask)  # pyright: ignore[reportArgumentType] -- exercise invalid input


@pytest.mark.parametrize("field,value", [
    ("jetformer_flow_steps", 0),
    ("jetformer_flow_depth", True), ("jetformer_flow_hidden", 15),
])
def test_reject_invalid_flow_config(single_band_config, field, value):
    kwargs = {**single_band_config.to_dict(), field: value}
    with pytest.raises(ValueError):
        AstroPT3Config(**kwargs)


def test_hf_packing_normalization_backward_and_save_load(tmp_path, single_band_config, tiny_config):
    torch.manual_seed(6)
    cfg = single_band_config
    model = AstroPT3Model(cfg)
    for flow in model.flows.values():
        assert isinstance(flow, JetFormerFlow)
        for block in flow.blocks:
            assert not block.get_parameter("out_proj.weight").any()
            assert not block.get_parameter("out_proj.bias").any()
        activate(flow)
    record = make_record(3, image_only_fraction=0)
    obj = ObjectSequencer(cfg).build(record)
    original = ObjectSequencer(tiny_config).build(record)
    for name in obj.values:
        assert torch.equal(obj.values[name], original.values[name])
        assert torch.equal(obj.positions[name], original.positions[name])
    batch = PackedCollator(cfg, seq_len=2 * len(obj) + 10)([obj, obj])
    model.train()
    loss = model(**batch).loss
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())
    model.eval()
    tight = PackedCollator(cfg, seq_len=len(obj))([obj])
    with torch.no_grad():
        expected = model(**tight).loss
        torch.testing.assert_close(model(**batch).loss, expected, atol=1e-4, rtol=1e-5)
    model.save_pretrained(tmp_path / "model")
    restored = AstroPT3Model.from_pretrained(tmp_path / "model").eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(**tight).loss, expected, atol=1e-6, rtol=1e-6)
    assert restored.config.jetformer_flow_depth == 1


def test_generation_uses_latent_prefixes_and_complete_span_inverse(single_band_config):
    torch.manual_seed(7)
    cfg = single_band_config
    model = AstroPT3Model(cfg).eval()
    for flow in model.flows.values():
        activate(flow)
    obj = ObjectSequencer(cfg).build(make_record(3, image_only_fraction=0))
    # Only spectra are generated; images/scalars are conditioned on when preceding them.
    first = generate(model, obj, {"spectra"}, n=2, generator=torch.Generator().manual_seed(5))
    second = generate(model, obj, {"spectra"}, n=2, generator=torch.Generator().manual_seed(5))
    assert first["spectra"].shape == (2, 122, 64)
    assert torch.isfinite(first["spectra"]).all()
    torch.testing.assert_close(first["spectra"], second["spectra"], atol=0, rtol=0)
    reconstructed = reconstruct(model, obj)
    assert reconstructed["legacy_north_g"].shape == (144, 64)
    assert torch.isfinite(reconstructed["spectra"]).all()


def load_recipe(name):
    import yaml

    return yaml.safe_load((RECIPES / name).read_text())


@pytest.mark.parametrize("recipe", sorted(RECIPES.glob("*.yaml")), ids=lambda p: p.stem)
def test_flow_width_follows_trunk_rule(recipe):
    config = load_recipe(recipe.name)["model"]["model_config"]
    assert config["jetformer_flow_hidden"] == min(config["hidden_size"] // 4, 512)
    assert (config["jetformer_flow_steps"], config["jetformer_flow_depth"], config["jetformer_flow_heads"]) == (8, 4, 8)


@pytest.mark.parametrize("name,flow", [
    ("../controls/astropt3-70m-north", 72_636_800),
    ("astropt3-70m", 99_004_800),
    ("astropt3-410m", 386_745_728),
])
def test_recipe_flow_parameter_counts(name, flow):
    config = load_recipe(f"{name}.yaml")["model"]["model_config"]
    config["_attn_implementation"] = "sdpa"  # Same geometry, no CUDA imports for a CPU count gate.
    with torch.device("meta"):
        model = AstroPT3Model(AstroPT3Config(**config))
    assert sum(p.numel() for p in model.flows.parameters()) == flow


def test_compile_couplings_toggle_and_env_validation(monkeypatch):
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", torch._dynamo.config.cache_size_limit)
    monkeypatch.delenv(COMPILE_FLOWS_ENV, raising=False)
    default_flow = small_flow()
    assert not default_flow.compile_couplings
    assert default_flow.blocks[0]._compiled_call_impl is None

    monkeypatch.setenv(COMPILE_FLOWS_ENV, "1")
    env_flow = small_flow()
    assert env_flow.compile_couplings
    assert all(isinstance(block, FlowCoupling) for block in env_flow.blocks)
    assert all(block._compiled_call_impl is not None for block in env_flow.blocks)
    assert list(env_flow.state_dict()) == list(default_flow.state_dict())
    assert not any("_orig_mod" in key for key in env_flow.state_dict())

    assert not small_flow(compile_couplings=False).compile_couplings
    monkeypatch.setenv(COMPILE_FLOWS_ENV, "0")
    assert small_flow(compile_couplings=True).compile_couplings

    with torch.device("meta"):
        meta_flow = small_flow(compile_couplings=True)
    assert meta_flow.compile_couplings

    monkeypatch.setenv(COMPILE_FLOWS_ENV, "maybe")
    with pytest.raises(ValueError, match=COMPILE_FLOWS_ENV):
        small_flow()
    monkeypatch.delenv(COMPILE_FLOWS_ENV, raising=False)
    with pytest.raises(ValueError, match="compile_couplings"):
        small_flow(compile_couplings=1)  # pyright: ignore[reportArgumentType] -- exercise invalid input


@pytest.mark.parametrize("checkpoint_couplings", [False, True])
@pytest.mark.parametrize("pos_type", ["index", "continuous"])
def test_compiled_couplings_match_eager_forward_backward_and_reverse(monkeypatch, checkpoint_couplings, pos_type):
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", torch._dynamo.config.cache_size_limit)
    torch.manual_seed(116)
    eager = activate(
        JetFormerFlow(
            8, steps=2, hidden_dim=16, depth=1, num_heads=2,
            pos_type=pos_type, max_positions=16, checkpoint_couplings=checkpoint_couplings,
            compile_couplings=False,
        )
    ).bfloat16().train()
    compiled = JetFormerFlow(
        8, steps=2, hidden_dim=16, depth=1, num_heads=2,
        pos_type=pos_type, max_positions=16, checkpoint_couplings=checkpoint_couplings,
        compile_couplings=False,
    ).bfloat16().train()
    compiled.load_state_dict(eager.state_dict(), strict=True)
    compiled.compile_coupling_blocks(backend="aot_eager")

    assert list(compiled.state_dict()) == list(eager.state_dict())
    assert not any("_orig_mod" in key for key in compiled.state_dict())

    if pos_type == "index":
        values = torch.randn(3 * 6, 8, dtype=torch.bfloat16)
        positions = torch.arange(6).repeat(3)
        ids = torch.arange(3).repeat_interleave(6)
    else:
        values = torch.randn(11, 8, dtype=torch.bfloat16)
        positions = torch.randn(11, 1)
        ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1])

    ze, lde = eager(values, positions, ids)
    zc, ldc = compiled(values, positions, ids)
    torch.testing.assert_close(zc, ze, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(ldc, lde, atol=1e-3, rtol=1e-3)
    (ze.square().mean() - lde.mean()).backward()
    (zc.square().mean() - ldc.mean()).backward()
    for pe, pc in zip(eager.parameters(), compiled.parameters(), strict=True):
        assert pe.grad is not None and pc.grad is not None
        torch.testing.assert_close(pc.grad, pe.grad, atol=2e-2, rtol=2e-2)

    # Empty modality stays connected to autograd without entering compiled blocks.
    compiled.zero_grad(set_to_none=True)
    empty_pos = torch.empty((0,), dtype=torch.long) if pos_type == "index" else torch.empty((0, 1))
    ez, eld = compiled(torch.empty((0, 8), dtype=torch.bfloat16), empty_pos, torch.empty((0,), dtype=torch.long))
    (ez.sum() + eld.sum()).backward()
    assert all(p.grad is not None and not p.grad.any() for p in compiled.parameters())

    # Eval + reverse roundtrip matches eager.
    compiled.eval()
    with torch.no_grad():
        zf, ldf = compiled(values, positions, ids)
        rec, inv_ld = compiled(zf, positions, ids, reverse=True)
    torch.testing.assert_close(rec, values.float(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(ldf, -inv_ld, atol=5e-2, rtol=5e-2)


def test_compiled_couplings_share_graphs_with_zero_recompiles_across_batch_sizes(monkeypatch):
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", torch._dynamo.config.cache_size_limit)
    torch._dynamo.reset()
    compile_calls = 0

    def counting_backend(gm, example_inputs):
        nonlocal compile_calls
        compile_calls += 1
        return gm.forward

    eagers, compileds = [], []
    for seed in (10, 20, 30):
        torch.manual_seed(seed)
        eager = activate(
            JetFormerFlow(
                8, steps=2, hidden_dim=16, depth=1, num_heads=2, pos_type="index", max_positions=16,
                checkpoint_couplings=False, compile_couplings=False,
            )
        ).train()
        compiled = JetFormerFlow(
            8, steps=2, hidden_dim=16, depth=1, num_heads=2, pos_type="index", max_positions=16,
            checkpoint_couplings=False, compile_couplings=False,
        ).train()
        compiled.load_state_dict(eager.state_dict(), strict=True)
        compiled.compile_coupling_blocks(backend=counting_backend)
        eagers.append(eager)
        compileds.append(compiled)

    for batch_objects in (2, 3, 5, 4, 7, 6):
        values = torch.randn(batch_objects * 6, 8)
        positions = torch.arange(6).repeat(batch_objects)
        ids = torch.arange(batch_objects).repeat_interleave(6)
        outputs = []
        for eager, compiled in zip(eagers, compileds, strict=True):
            ze, lde = eager(values, positions, ids)
            zc, ldc = compiled(values, positions, ids)
            torch.testing.assert_close(zc, ze, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(ldc, lde, atol=1e-4, rtol=1e-4)
            (zc.square().mean() - ldc.mean()).backward()
            outputs.append(zc.detach())
        assert not torch.allclose(outputs[0], outputs[1])

    # Block 0 sees requires_grad=False input, block 1 sees requires_grad=True;
    # identical-shape flows and all dynamic batch sizes B >= 2 share those 2 graphs.
    assert compile_calls == 2


def test_compiled_heterogeneous_modalities_do_not_hit_default_recompile_limit(monkeypatch):
    # Regression guard: all modalities share FlowCoupling.forward.__code__, so
    # AstroPT3's heterogeneous (dim, pos_type, ragged/uniform, B=1/B>=2, train/eval)
    # signatures must not trip Dynamo's default cache_size_limit of 8.
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 8)
    torch._dynamo.reset()
    compile_calls = 0

    def counting_backend(gm, example_inputs):
        nonlocal compile_calls
        compile_calls += 1
        return gm.forward

    flows = [
        JetFormerFlow(16, steps=2, hidden_dim=16, depth=1, num_heads=2, pos_type="index", max_positions=16, checkpoint_couplings=False, compile_couplings=False).bfloat16(),
        JetFormerFlow(16, steps=2, hidden_dim=16, depth=1, num_heads=2, pos_type="index", max_positions=16, checkpoint_couplings=False, compile_couplings=False).bfloat16(),
        JetFormerFlow(12, steps=2, hidden_dim=16, depth=1, num_heads=2, pos_type="index", max_positions=16, checkpoint_couplings=False, compile_couplings=False).bfloat16(),
        JetFormerFlow(16, steps=2, hidden_dim=16, depth=1, num_heads=2, pos_type="continuous", max_positions=16, checkpoint_couplings=True, compile_couplings=False).bfloat16(),
    ]
    for flow in flows:
        flow.compile_coupling_blocks(backend=counting_backend)
    assert torch._dynamo.config.cache_size_limit >= 64

    def run_step(batch_sizes, spec_lens):
        for flow, dim in ((flows[0], 16), (flows[1], 16), (flows[2], 12)):
            for b in batch_sizes:
                z, ld = flow(torch.randn(b * 6, dim, dtype=torch.bfloat16), torch.arange(6).repeat(b), torch.arange(b).repeat_interleave(6))
                (z.square().mean() - ld.mean()).backward()
        for lens in spec_lens:
            ids = torch.cat([torch.full((length,), i) for i, length in enumerate(lens)])
            z, ld = flows[3](torch.randn(sum(lens), 16, dtype=torch.bfloat16), torch.randn(sum(lens), 1), ids)
            (z.square().mean() - ld.mean()).backward()

    run_step((1, 2), ([5], [5, 5], [4, 7]))
    warmed_train_graphs = compile_calls
    # New unseen batch sizes and ragged lengths must trigger zero recompiles.
    run_step((3, 5), ([6, 6, 6], [3, 5, 9], [2, 8, 10, 11]))
    assert compile_calls == warmed_train_graphs

    # Eval + reverse across all signatures fits cleanly under the bumped limit,
    # and each uniform no_grad pass compiles 1 graph (block 0 shares block 1+'s graph).
    with torch.no_grad():
        for flow, dim in ((flows[0], 16), (flows[1], 16), (flows[2], 12)):
            flow.eval()
            pos = torch.arange(6).repeat(2)
            ids = torch.arange(2).repeat_interleave(6)
            expected_new = 0 if flow is flows[1] else 1
            before = compile_calls
            z, _ = flow(torch.randn(12, dim, dtype=torch.bfloat16), pos, ids)
            assert compile_calls - before == expected_new
            before = compile_calls
            flow(z, pos, ids, reverse=True)
            assert compile_calls - before == expected_new
        flows[3].eval()
        pos = torch.randn(11, 1)
        ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1])
        before = compile_calls
        z, _ = flows[3](torch.randn(11, 16, dtype=torch.bfloat16), pos, ids)
        assert compile_calls - before == 1
        before = compile_calls
        flows[3](z, pos, ids, reverse=True)
        assert compile_calls - before == 1
