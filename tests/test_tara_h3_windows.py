"""Window samplers (H3 Hybrid Windows, upscale between stages): the layout and the token drop follow the ACTUAL window.

Local additions (jb/main), not upstream: extra_conds builds one layout per sampling run, a window sampler then hands the
model a different target (and a different slice of the motion video) per window, and core rebuilds any layout whose
signature does not match.
"""
import copy
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tara_h3'))
import minimax_h3_native_temporal as node
import minimax_h3_token_drop as drop


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


CORE = load('tara_windows_layout_fixture', ROOT / 'tests/fixtures/comfy_h3_layout_8cfe5e1.py')
NET = type('MiniMaxH3Model', (), {'_embed_and_pack': lambda self, *a: None})()


class Model:
    def __init__(self): self.model_options = {}
    def clone(self): m = Model(); m.model_options = copy.deepcopy(self.model_options); return m
    def get_model_object(self, key): return NET
    def set_model_unet_function_wrapper(self, w): self.model_options['model_function_wrapper'] = w


def refs():
    # one picture, then the motion video with its own audio: 7 latent frames = 22 pixel frames
    return [dict(kind='image', latent_h=4, latent_w=8), dict(kind='video_audio', latent_h=8, latent_w=4, latent_t=7, ref_audio_t=3)]


MOTION_START, MOTION_ROWS = 3 + 8 + 6, 7 * 4 * 2  # text + image + reference audio precede the motion video


def call(wrapper, fn, payload, height=8, width=8, frame0=None, sigma=1.0):
    options = {} if frame0 is None else {'mmh3_control_frame0': frame0}
    conds = dict(minimax_payload=payload, c_crossattn=torch.zeros(1, 3, 8),
                 latent_shapes=[(1, 24, 7, height, width), (1, 32, 2, 2)])
    if options:
        conds['transformer_options'] = options
    return wrapper(fn, dict(input=torch.zeros(1), timestep=torch.full((1,), sigma), c=conds))


def two_windows(height=64, width=128):
    """44 frames = two 22-frame windows; the bright square moves along the top in the first and the bottom in the second."""
    x = torch.zeros(44, height, width, 3)
    x[..., 0] = torch.linspace(0, 0.3, width)
    for t in range(22):
        x[t, 0:32, 4 * t:32 + 4 * t] = 1.0
        x[22 + t, 32:64, 4 * t:32 + 4 * t] = 1.0
    return x


def times(layout, a, b):
    return torch.unique_consecutive(layout.position_ids[a:b, 0])


def test_context_windows_and_upscale_align_the_actual_target_layout():
    r = refs()
    native = CORE.PackedLayout(3, 12, 8, 8, 4, refs=r)  # extra_conds saw the whole run, not one window
    before = native.position_ids.clone()
    payload = dict(layout=native, refs=r)
    wrapper = node.patch_temporal_model(Model()).model_options['model_function_wrapper']
    layouts = []
    for height, width in [(8, 8), (8, 8), (16, 12), (8, 8)]:
        def fn(x, t, **c):
            layout = c['minimax_payload']['layout']
            layouts.append(layout)
            assert layout.signature == (3, 7, height, width, 2)  # core accepts it as-is
            ta, tb, _ = next(s for s in layout.segments if s[2] == 'video')
            torch.testing.assert_close(times(layout, MOTION_START, MOTION_START + MOTION_ROWS), times(layout, ta, tb), rtol=0, atol=1e-9)
            assert 'optimized_attention_override' in c['transformer_options']
            return 'ok'
        assert call(wrapper, fn, payload, height, width) == 'ok'
    assert layouts[0] is layouts[1] and layouts[2] is not layouts[1]
    assert layouts[3] is layouts[0]  # coming back to a window reuses its layout (plan caches key on identity)
    assert payload['layout'] is native
    torch.testing.assert_close(native.position_ids, before, rtol=0, atol=0)


def test_bias_only_mode_keeps_native_positions_on_the_actual_window():
    r = refs()
    native = CORE.PackedLayout(3, 12, 8, 8, 4, refs=r)
    wrapper = node.patch_temporal_model(Model(), reference_mode=node.REFERENCE_MODES[1]).model_options['model_function_wrapper']
    for height, width in [(8, 8), (16, 12)]:
        seen = {}
        def fn(x, t, **c):
            seen['layout'] = c['minimax_payload']['layout']
            seen['override'] = c['transformer_options']['optimized_attention_override']
            return 'ok'
        assert call(wrapper, fn, dict(layout=native, refs=r), height, width) == 'ok'
        expected = CORE.PackedLayout(3, 7, height, width, 2, refs=r)
        assert seen['layout'].signature == expected.signature
        torch.testing.assert_close(seen['layout'].position_ids, expected.position_ids)  # native RoPE of the real window
        aligned, _, _ = node.temporal_layout(expected, r, None)
        ctx = [c.cell_contents for c in seen['override'].__closure__ if isinstance(c.cell_contents, node.core.TemporalContext)][0]
        torch.testing.assert_close(ctx.times[0], aligned.position_ids[:, 0].float() / 40.0)  # bias on the aligned clock
        assert ctx.times.shape[1] == expected.seq_len  # same row count the blocks will see, so the bias really runs


def test_structure_guidance_free_pass_follows_the_resized_window():
    r = refs()
    native = CORE.PackedLayout(3, 12, 8, 8, 4, refs=r)
    payload = dict(layout=native, refs=r)
    wrapper = node.patch_temporal_model(Model(), structure_guidance=1.5).model_options['model_function_wrapper']
    free_layouts = []
    for height, width in [(8, 8), (16, 12), (16, 12)]:
        def fn(x, t, **c):
            p = c['minimax_payload']
            video = any(ref['kind'] == 'video_audio' for ref in p['refs'])
            assert p['layout'].signature == (3, 7, height, width, 2)  # both passes
            assert video == ('optimized_attention_override' in c.get('transformer_options', {}))
            if not video:
                free_layouts.append(p['layout'])
                assert [k for _, _, k in p['layout'].segments] == ['text', 'ref_img', 'audio', 'video']
            return torch.full((1,), 3. if video else 1.)
        assert float(call(wrapper, fn, payload, height, width, sigma=.8)) == 4.
    assert free_layouts[0] is not free_layouts[1] and free_layouts[1] is free_layouts[2]
    assert payload['layout'] is native


def test_window_frames_take_the_window_at_its_timeline_frame():
    frames = torch.arange(60).float()[:, None, None, None].expand(60, 2, 2, 3)
    window, start = drop.window_frames(frames, 17, 7)
    assert start == 17 and window.shape[0] == 22 and float(window[0, 0, 0, 0]) == 17.
    assert drop.window_frames(frames, 0, 7)[1] == 0
    # a clip exactly one reference long is not windowed: every window sees the same frames
    whole, start = drop.window_frames(frames[:30], 204, 7)
    assert start == 0 and whole.shape[0] == 22
    with pytest.raises(ValueError, match='window starts at frame 50'):
        drop.window_frames(frames, 50, 7)  # never clamp to the wrong frames
    with pytest.raises(ValueError, match='needs 22'):
        drop.window_frames(frames[:10], 0, 7)


@pytest.mark.parametrize('mode', node.REFERENCE_MODES)
def test_token_drop_measures_each_window_on_its_own_frames(mode, monkeypatch):
    r, frames = refs(), two_windows()
    native = CORE.PackedLayout(3, 12, 8, 8, 4, refs=r)
    measured = []
    original = drop.keep_mask
    monkeypatch.setattr(drop, 'keep_mask', lambda f, *a, **k: (measured.append(f.clone()), original(f, *a, **k))[1])
    wrapper = node.patch_temporal_model(Model(), token_drop_share=0.5, reference_frames=frames, reference_mode=mode,
                                        backend=node.BACKENDS[0]).model_options['model_function_wrapper']
    layouts = {}
    for step in range(3):  # a joint stage alternates between the windows on every step
        for frame0, (height, width) in ((0, (8, 8)), (22, (8, 8))):
            seen = {}
            def fn(x, t, **c):
                seen['layout'] = c['minimax_payload']['layout']
                seen['override'] = c['transformer_options']['optimized_attention_override']
                return 'ok'
            assert call(wrapper, fn, dict(layout=native, refs=r), height, width, frame0=frame0) == 'ok'
            layout = seen['layout']
            full = CORE.PackedLayout(3, 7, height, width, 2, refs=r)
            keep_src = original(frames[frame0:frame0 + 22], 7, 4, 2, 0.5)
            dropped = torch.ones(full.seq_len, dtype=torch.bool)
            dropped[layout._tara_keep] = False
            assert layout.signature == full.signature and layout._tara_full.signature == full.signature
            assert layout.seq_len == full.seq_len - int((~keep_src).sum())
            # exactly this window's predictable motion rows are gone, nothing else
            assert torch.equal(torch.nonzero(dropped).flatten() - MOTION_START, torch.nonzero(~keep_src).flatten())
            ctx = [c.cell_contents for c in seen['override'].__closure__ if isinstance(c.cell_contents, node.core.TemporalContext)][0]
            assert ctx.times.shape[1] == layout.seq_len  # the bias sees the pruned rows, so it is not skipped
            if step:
                assert layouts[frame0] is layout  # stable per window
            layouts[frame0] = layout
    assert len(measured) == 2  # block matching once per window, not once per model call
    assert torch.equal(measured[0], frames[:22]) and torch.equal(measured[1], frames[22:])
    assert not torch.equal(layouts[0]._tara_keep, layouts[22]._tara_keep)  # the two windows move in different places


def test_token_drop_follows_an_upscale_between_stages():
    r, frames = refs(), two_windows()
    native = CORE.PackedLayout(3, 7, 8, 8, 2, refs=r)
    wrapper = node.patch_temporal_model(Model(), token_drop_share=0.5, reference_frames=frames,
                                        backend=node.BACKENDS[0]).model_options['model_function_wrapper']
    seen = []
    def fn(x, t, **c):
        seen.append(c['minimax_payload']['layout'])
        return 'ok'
    for height, width in [(8, 8), (16, 12)]:
        assert call(wrapper, fn, dict(layout=native, refs=r), height, width, frame0=22) == 'ok'
    assert seen[0].signature == (3, 7, 8, 8, 2) and seen[1].signature == (3, 7, 16, 12, 2)
    # the reference keeps its own grid through the upscale, so the same rows are dropped
    assert seen[0]._tara_full.seq_len - seen[0].seq_len == seen[1]._tara_full.seq_len - seen[1].seq_len


def test_standalone_drop_follows_the_window_and_the_resized_target():
    r, frames = refs(), two_windows()
    native = CORE.PackedLayout(3, 12, 8, 8, 4, refs=r)
    wrapper = drop.patch_token_drop(Model(), frames, 0.5).model_options['model_function_wrapper']
    seen = {}
    for step in range(2):
        for frame0, (height, width) in ((0, (8, 8)), (22, (16, 12))):
            def fn(x, t, **c):
                return c['minimax_payload']['layout']
            layout = call(wrapper, fn, dict(layout=native, refs=r), height, width, frame0=frame0)
            full = CORE.PackedLayout(3, 7, height, width, 2, refs=r)
            # core would rebuild (and so undo the drop on) any layout with another signature
            assert layout.signature == full.signature and layout.seq_len < full.seq_len
            assert torch.equal(layout.position_ids, full.position_ids[layout._tara_keep])  # native RoPE
            keep_src = drop.keep_mask(frames[frame0:frame0 + 22], 7, 4, 2, 0.5)
            dropped = torch.ones(full.seq_len, dtype=torch.bool)
            dropped[layout._tara_keep] = False
            assert torch.equal(torch.nonzero(dropped).flatten() - MOTION_START, torch.nonzero(~keep_src).flatten())
            if step:
                assert seen[frame0] is layout
            seen[frame0] = layout


def test_drop_node_before_tara_is_applied_per_window_by_tara():
    r, frames = refs(), two_windows()
    native = CORE.PackedLayout(3, 12, 8, 8, 4, refs=r)
    chained = node.patch_temporal_model(drop.patch_token_drop(Model(), frames, 0.5), strength=0.0,
                                        reference_mode=node.REFERENCE_MODES[1])
    wrapper = chained.model_options['model_function_wrapper']
    for frame0 in (0, 22):
        def fn(x, t, **c):
            return c['minimax_payload']['layout']
        layout = call(wrapper, fn, dict(layout=native, refs=r), frame0=frame0)
        keep_src = drop.keep_mask(frames[frame0:frame0 + 22], 7, 4, 2, 0.5)
        assert layout.signature == (3, 7, 8, 8, 2)
        assert layout._tara_full.seq_len - layout.seq_len == int((~keep_src).sum())  # pruned once, on this window


def _closure(override, kind):
    return [c.cell_contents for c in override.__closure__ if isinstance(c.cell_contents, kind)]


def _plan(override):
    return [c.cell_contents for c in override.__closure__ if hasattr(c.cell_contents, 'preserve_mass')][0]


def test_redistribute_mode_keeps_native_positions_and_one_mass_preserving_plan_per_window():
    import math
    r = refs()
    native = CORE.PackedLayout(3, 12, 8, 8, 4, refs=r)
    wrapper = node.patch_temporal_model(Model(), reference_mode=node.REFERENCE_MODES[2], reference_mass=0.5,
                                        backend=node.BACKENDS[0]).model_options['model_function_wrapper']
    plans = []
    for height, width in [(8, 8), (16, 12), (8, 8)]:
        seen = {}
        def fn(x, t, **c):
            seen['layout'] = c['minimax_payload']['layout']
            seen['override'] = c['transformer_options']['optimized_attention_override']
            return 'ok'
        assert call(wrapper, fn, dict(layout=native, refs=r), height, width) == 'ok'
        expected = CORE.PackedLayout(3, 7, height, width, 2, refs=r)
        torch.testing.assert_close(seen['layout'].position_ids, expected.position_ids)  # native RoPE of the real window
        aligned, source, target = node.temporal_layout(expected, r, None)
        ctx = _closure(seen['override'], node.core.TemporalContext)[0]
        torch.testing.assert_close(ctx.times[0], aligned.position_ids[:, 0].float() / 40.0)  # bias on the aligned clock
        plan = _plan(seen['override'])
        assert plan.preserve_mass is True and plan.mass_log == pytest.approx(math.log(0.5))
        # the plan is this window's: its target rows are the resized target, not the run's first layout
        assert (plan.target_start, plan.target_stop) == (int(torch.nonzero(target)[0]), int(torch.nonzero(target)[-1]) + 1)
        assert plan.target_frame_rows == (height // 2) * (width // 2)
        plans.append(plan)
    assert plans[0] is not plans[1] and plans[2] is plans[0]


def test_redistribute_runs_the_mass_preserving_partition_math_on_the_window_the_blocks_see(monkeypatch):
    # Dense float64 check of the whole chain for one resized window: wrapper -> plan -> partition attention.
    r = refs()
    native = CORE.PackedLayout(3, 12, 8, 8, 4, refs=r)
    strength, window, falloff, cap, mass = 2., .2, .25, 6., 0.6
    def oracle(q, k, v):
        s = q.double() @ k.double().transpose(-1, -2) / q.shape[-1] ** .5
        return (s.softmax(-1) @ v.double()).to(q.dtype), torch.logsumexp(s, -1).float()
    original = node.fast.attention
    monkeypatch.setattr(node.fast, 'attention', lambda q, k, v, plan, **kw: original(q, k, v, plan, **dict(kw, flash=oracle)))
    wrapper = node.patch_temporal_model(Model(), strength=strength, window=window, falloff=falloff, cap=cap,
                                        reference_mode=node.REFERENCE_MODES[2], reference_mass=mass,
                                        backend=node.BACKENDS[0]).model_options['model_function_wrapper']
    seen = {}
    def fn(x, t, **c):
        seen['override'] = c['transformer_options']['optimized_attention_override']
        return 'ok'
    call(wrapper, fn, dict(layout=native, refs=r), 16, 12)
    expected = CORE.PackedLayout(3, 7, 16, 12, 2, refs=r)
    aligned, source, target = node.temporal_layout(expected, r, None)
    n = expected.seq_len
    torch.manual_seed(2)
    q, k, v = [torch.randn(1, 2, n, 8) for _ in range(3)]
    out = seen['override'](None, q, k, v, 2, skip_reshape=True, skip_output_reshape=True)
    scores = q.double() @ k.double().transpose(-1, -2) / 8 ** .5
    t = aligned.position_ids[:, 0].double() / 40
    pen = (strength * (torch.relu((t[:, None] - t[None, :]).abs() - window) / falloff).square()).clamp(max=cap)
    rows, src = target.nonzero().flatten(), source.nonzero().flatten()
    sub = scores[:, :, rows][:, :, :, src] - pen[rows][:, src]
    shift = scores[:, :, rows][:, :, :, src].logsumexp(-1, keepdim=True) - sub.logsumexp(-1, keepdim=True) + torch.log(torch.tensor(mass))
    biased = scores.clone()
    biased[:, :, rows[:, None], src[None, :]] = sub + shift
    torch.testing.assert_close(out, (biased.softmax(-1) @ v.double()).to(q.dtype), atol=1e-5, rtol=1e-4)
    native_share = scores.softmax(-1)[:, :, rows][:, :, :, src].sum(-1)
    new_share = biased.softmax(-1)[:, :, rows][:, :, :, src].sum(-1)
    # logit shift log(mass): the motion video's odds against everything else scale by `mass`
    torch.testing.assert_close(new_share / (1 - new_share), mass * native_share / (1 - native_share))


def test_redistribute_with_token_drop_gives_each_window_its_own_per_row_plan():
    import math
    r, frames = refs(), two_windows()
    native = CORE.PackedLayout(3, 12, 8, 8, 4, refs=r)
    chained = node.patch_temporal_model(drop.patch_token_drop(Model(), frames, 0.5), reference_mode=node.REFERENCE_MODES[2],
                                        reference_mass=0.8, backend=node.AUTO)
    wrapper = chained.model_options['model_function_wrapper']
    plans, keeps = {}, {}
    for step in range(2):
        for frame0 in (0, 22):
            seen = {}
            def fn(x, t, **c):
                seen['layout'] = c['minimax_payload']['layout']
                seen['override'] = c['transformer_options']['optimized_attention_override']
                return 'ok'
            assert call(wrapper, fn, dict(layout=native, refs=r), frame0=frame0) == 'ok'
            layout = seen['layout']
            full = CORE.PackedLayout(3, 7, 8, 8, 2, refs=r)
            keep_src = drop.keep_mask(frames[frame0:frame0 + 22], 7, 4, 2, 0.5)
            assert torch.equal(layout.position_ids, full.position_ids[layout._tara_keep])  # native RoPE, pruned rows
            plan = _plan(seen['override'])
            assert isinstance(plan, node.augmented.LazyPlan) and plan.prefer_fused
            assert plan.preserve_mass is True and plan.mass_log == pytest.approx(math.log(0.8))
            times, sa, sb, ta, tb = plan.rows(torch.device('cpu'))
            # what the one-pass kernel reads: this window's kept motion rows with their own times, then the target
            assert times.numel() == layout.seq_len and sb - sa == int(keep_src.sum()) and sa == MOTION_START
            aligned, source, target = node.temporal_layout(full, r, None)
            torch.testing.assert_close(times, aligned.position_ids[layout._tara_keep, 0].float() / 40.0)
            kept_target = torch.nonzero(target[layout._tara_keep]).flatten()
            assert (ta, tb) == (int(kept_target[0]), int(kept_target[-1]) + 1) and tb - ta == int(target.sum())
            if step:
                assert plans[frame0] is plan
            plans[frame0], keeps[frame0] = plan, layout._tara_keep
    assert plans[0] is not plans[22]
    assert not torch.equal(keeps[0], keeps[22])  # the two windows drop different rows


def test_redistribute_with_token_drop_refuses_to_run_without_the_one_pass_kernel(monkeypatch):
    # No silent fallback to the plain bias: that would change the mode the user picked.
    r, frames = refs(), two_windows()
    native = CORE.PackedLayout(3, 12, 8, 8, 4, refs=r)
    monkeypatch.setattr(node, 'fused', None)
    wrapper = node.patch_temporal_model(Model(), token_drop_share=0.5, reference_frames=frames,
                                        reference_mode=node.REFERENCE_MODES[2]).model_options['model_function_wrapper']
    seen = {}
    def fn(x, t, **c):
        seen['override'] = c['transformer_options']['optimized_attention_override']
        return 'ok'
    call(wrapper, fn, dict(layout=native, refs=r), frame0=0)
    n = _closure(seen['override'], node.core.TemporalContext)[0].times.shape[1]
    q = torch.randn(1, 2, n, 8)
    with pytest.raises(RuntimeError, match='Sage fused Triton kernel'):
        seen['override'](None, q, q, q, 2, skip_reshape=True, skip_output_reshape=True)


# ---- core's own context windows (MiniMax H3 Context Windows, ComfyUI #17989 / #17993) ----
# Core cuts a full-length reference video per window and hands the model a NEW payload per call, without a layout
# and without a frame number in transformer_options; install_window_marker stamps (run layout, first frame) on it.

def core_window_payload(full, r, frame0):
    """What the model wrapper receives for one of core's windows: this window's references, no layout, the stamp."""
    return {'refs': [dict(x) for x in r], drop.WINDOW_KEY: (full, frame0)}


class CorePatcher(Model):
    """A ModelPatcher with core's BaseModel._window_payload, as far as install_window_marker uses it."""
    def __init__(self):
        super().__init__()
        self.object_patches = {}
        self.model = type('Base', (), {})()
        self.model._window_payload = lambda payload, window: {k: v for k, v in payload.items() if k != 'layout'}
    def clone(self):
        m = CorePatcher(); m.model = self.model
        m.model_options = copy.deepcopy(self.model_options); m.object_patches = dict(self.object_patches)
        return m
    def get_model_object(self, key):
        if key == 'diffusion_model': return NET
        return self.object_patches.get(key, getattr(self.model, key))
    def add_object_patch(self, key, value): self.object_patches[key] = value


def test_window_marker_stamps_the_window_start_and_the_run_layout():
    r, frames = refs(), two_windows()
    full = CORE.PackedLayout(3, 12, 8, 8, 4, refs=r)
    window = type('W', (), {})()
    for build in (lambda: node.patch_temporal_model(CorePatcher()),
                  lambda: drop.patch_token_drop(CorePatcher(), frames, 0.5),
                  lambda: node.patch_temporal_model(drop.patch_token_drop(CorePatcher(), frames, 0.5))):
        patched = build()
        fn = patched.object_patches['_window_payload']
        for first, frame0 in ((0, 0), (5, 17), (10, 34), (7, 22)):
            window.index_list = list(range(first, first + 7))
            out = fn(dict(layout=full, refs=r), window)
            assert 'layout' not in out  # core's own result, plus the stamp
            assert out[drop.WINDOW_KEY][0] is full and out[drop.WINDOW_KEY][1] == frame0
        # one marker per model path, however many TARA-H3 nodes are chained
        assert not getattr(patched.model._window_payload, '_tara_window_marker', False)
        inner = [c.cell_contents for c in fn.__closure__ if callable(c.cell_contents)]
        assert not any(getattr(f, '_tara_window_marker', False) for f in inner)


@pytest.mark.parametrize('mode', node.REFERENCE_MODES)
def test_core_context_windows_get_their_own_layout_and_drop(mode, monkeypatch):
    r, frames = refs(), two_windows()
    full = CORE.PackedLayout(3, 12, 8, 8, 4, refs=[dict(r[0]), dict(r[1], latent_t=12, ref_audio_t=4)])
    measured = []
    original = drop.keep_mask
    monkeypatch.setattr(drop, 'keep_mask', lambda f, *a, **k: (measured.append(f.clone()), original(f, *a, **k))[1])
    wrapper = node.patch_temporal_model(Model(), token_drop_share=0.5, reference_frames=frames, reference_mode=mode,
                                        backend=node.BACKENDS[0]).model_options['model_function_wrapper']
    layouts = {}
    for step in range(3):  # sequential steps, then joint steps: a new payload dict on every call
        for frame0 in (0, 22):
            seen = {}
            def fn(x, t, **c):
                seen['layout'] = c['minimax_payload']['layout']
                seen['override'] = c['transformer_options']['optimized_attention_override']
                return 'ok'
            assert call(wrapper, fn, core_window_payload(full, r, frame0)) == 'ok'
            layout = seen['layout']
            window = CORE.PackedLayout(3, 7, 8, 8, 2, refs=r)
            keep_src = original(frames[frame0:frame0 + 22], 7, 4, 2, 0.5)
            dropped = torch.ones(window.seq_len, dtype=torch.bool)
            dropped[layout._tara_keep] = False
            assert layout.signature == window.signature and layout._tara_full.signature == window.signature
            assert torch.equal(torch.nonzero(dropped).flatten() - MOTION_START, torch.nonzero(~keep_src).flatten())
            ctx = [c.cell_contents for c in seen['override'].__closure__ if isinstance(c.cell_contents, node.core.TemporalContext)][0]
            assert ctx.times.shape[1] == layout.seq_len
            if step:
                assert layouts[frame0] is layout  # built once per window, not once per call
            layouts[frame0] = layout
    assert len(measured) == 2
    assert torch.equal(measured[0], frames[:22]) and torch.equal(measured[1], frames[22:])


def test_core_context_windows_without_drop_align_each_window():
    r = refs()
    full = CORE.PackedLayout(3, 12, 8, 8, 4, refs=r)
    wrapper = node.patch_temporal_model(Model(), structure_guidance=1.5).model_options['model_function_wrapper']
    seen = {0: [], 22: []}
    for step in range(2):
        for frame0 in (0, 22):
            def fn(x, t, **c):
                p = c['minimax_payload']
                assert p['layout'].signature == (3, 7, 8, 8, 2)
                if any(ref['kind'] == 'video_audio' for ref in p['refs']):
                    seen[frame0].append(p['layout'])
                    ta, tb, _ = next(s for s in p['layout'].segments if s[2] == 'video')
                    torch.testing.assert_close(times(p['layout'], MOTION_START, MOTION_START + MOTION_ROWS), times(p['layout'], ta, tb), rtol=0, atol=1e-9)
                    return torch.full((1,), 3.)
                return torch.full((1,), 1.)
            assert float(call(wrapper, fn, core_window_payload(full, r, frame0), sigma=.8)) == 4.
    # same window = same layout on the next step; the two windows never share one (their references differ)
    assert seen[0][0] is seen[0][1] and seen[22][0] is seen[22][1] and seen[0][0] is not seen[22][0]


def test_standalone_drop_on_core_context_windows():
    r, frames = refs(), two_windows()
    full = CORE.PackedLayout(3, 12, 8, 8, 4, refs=r)
    wrapper = drop.patch_token_drop(Model(), frames, 0.5).model_options['model_function_wrapper']
    seen = {}
    for step in range(2):
        for frame0 in (0, 22):
            layout = call(wrapper, lambda x, t, **c: c['minimax_payload']['layout'], core_window_payload(full, r, frame0))
            window = CORE.PackedLayout(3, 7, 8, 8, 2, refs=r)
            assert layout.signature == window.signature
            assert torch.equal(layout.position_ids, window.position_ids[layout._tara_keep])
            keep_src = drop.keep_mask(frames[frame0:frame0 + 22], 7, 4, 2, 0.5)
            assert window.seq_len - layout.seq_len == int((~keep_src).sum())
            if step:
                assert seen[frame0] is layout
            seen[frame0] = layout
    assert not torch.equal(seen[0]._tara_keep, seen[22]._tara_keep)


def test_missing_layout_without_a_window_stamp_still_raises():
    wrapper = node.patch_temporal_model(Model()).model_options['model_function_wrapper']
    with pytest.raises(RuntimeError, match='layout missing'):
        call(wrapper, lambda x, t, **c: 'ok', dict(refs=refs()))
