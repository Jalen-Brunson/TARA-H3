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
