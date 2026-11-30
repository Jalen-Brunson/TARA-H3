import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tara_h3'))
import minimax_h3_temporal_fast as fast
import minimax_h3_native_temporal_core as core


def oracle(q,k,v):
    scores=q.double()@k.double().transpose(-1,-2)/q.shape[-1]**.5
    return (scores.softmax(-1)@v.double()).to(q.dtype),scores.logsumexp(-1).float()


def test_exact_partition_matches_original_temporal_policy():
    torch.manual_seed(5)
    frames=7;sf=2;tf=3;n=4+frames*sf+2+frames*tf
    pos=torch.zeros(n,3,dtype=torch.float64)
    times=torch.tensor([0,1,5,9,13,17,18],dtype=torch.float64)*5/3
    pos[4:18,0]=times.repeat_interleave(sf)
    pos[20:,0]=times.repeat_interleave(tf)
    source=torch.zeros(n,dtype=torch.bool);source[4:18]=True
    target=torch.zeros(n,dtype=torch.bool);target[20:]=True
    q,k,v=[torch.randn(1,2,n,8) for _ in range(3)]
    for strength,cap in [(2.,6.),(0.,6.),(2.,0.),(10.,6.)]:
        plan=fast.make_plan(pos,source,target,strength,.2,.25,cap)
        ctx=core.TemporalContext(pos[:,0].float()[None]/40,source[None],target[None],torch.ones(1,n,dtype=torch.bool),strength,.2,.25,cap)
        actual=fast.attention(q,k,v,plan,flash=oracle,frame_chunk=3)
        expected=core.dense_reference(q,k,v,ctx)
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)


def test_preserve_mass_redistributes_motion_attention_without_changing_its_share():
    torch.manual_seed(6)
    frames=7;sf=2;tf=3;n=4+frames*sf+2+frames*tf
    pos=torch.zeros(n,3,dtype=torch.float64)
    times=torch.tensor([0,1,5,9,13,17,18],dtype=torch.float64)*5/3
    pos[4:18,0]=times.repeat_interleave(sf)
    pos[20:,0]=times.repeat_interleave(tf)
    source=torch.zeros(n,dtype=torch.bool);source[4:18]=True
    target=torch.zeros(n,dtype=torch.bool);target[20:]=True
    q,k,v=[torch.randn(1,2,n,8) for _ in range(3)]
    strength,window,falloff,cap=2.,.2,.25,6.
    plan=fast.make_plan(pos,source,target,strength,window,falloff,cap);plan.preserve_mass=True
    actual=fast.attention(q,k,v,plan,flash=oracle,frame_chunk=3)
    scores=q.double()@k.double().transpose(-1,-2)/q.shape[-1]**.5
    t=pos[:,0]/40;dt=(t[:,None]-t[None,:]).abs()
    pen=(strength*(torch.relu(dt-window)/falloff).square()).clamp(max=cap)
    biased=scores.clone();rows=target.nonzero().flatten();src=source.nonzero().flatten()
    sub=scores[:,:,rows][:,:,:,src]-pen[rows][:,src]
    shift=scores[:,:,rows][:,:,:,src].logsumexp(-1,keepdim=True)-sub.logsumexp(-1,keepdim=True)
    biased[:,:,rows[:,None],src[None,:]]=sub+shift
    expected=(biased.softmax(-1)@v.double()).to(q.dtype)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
    native=(scores.softmax(-1)@v.double()).to(q.dtype)
    assert not torch.allclose(actual[:,:,rows],native[:,:,rows])  # the bias does move attention within the video
    w_native=scores.softmax(-1)[:,:,rows][:,:,:,src].sum(-1);w_new=biased.softmax(-1)[:,:,rows][:,:,:,src].sum(-1)
    torch.testing.assert_close(w_new,w_native)  # ...but the motion video's total share is the native one


def test_fused_redistribute_matches_partitions():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')
    try:
        import minimax_h3_temporal_triton as tri
    except Exception:
        pytest.skip('needs triton + sageattention')
    torch.manual_seed(3)
    frames, sf, tf, text = 9, 70, 70, 600
    n = text + frames * sf + 300 + frames * tf
    pos = torch.zeros(n, 3, dtype=torch.float64)
    times = torch.arange(frames, dtype=torch.float64) * (40 * 4 / 24)
    sa, sb = text, text + frames * sf; ta, tb = sb + 300, sb + 300 + frames * tf
    pos[sa:sb, 0] = times.repeat_interleave(sf); pos[ta:tb, 0] = times.repeat_interleave(tf)
    src = torch.zeros(n, dtype=torch.bool); src[sa:sb] = True
    tgt = torch.zeros(n, dtype=torch.bool); tgt[ta:tb] = True
    plan = fast.make_plan(pos, src, tgt, 2., .2, .25, 6.); plan.preserve_mass = True; plan.mass_log = -0.5
    q, k, v = [torch.randn(1, 4, n, 128, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
    ref = fast.attention(q, k, v, plan).float()
    out = tri.attention(q, k, v, plan, 2., .2, .25, 6.).float()
    assert ((out - ref).norm() / ref.norm()).item() < 0.03  # INT8 QK, like sage partitions


def test_fused_redistribute_with_pruned_motion_rows_matches_dense():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip('needs CUDA')
    try:
        import minimax_h3_temporal_triton as tri
    except Exception:
        pytest.skip('needs triton + sageattention')
    torch.manual_seed(4)
    # token drop: every motion frame keeps a different number of rows
    kept = [70, 31, 52, 18, 66, 40, 25, 70, 44]
    tf, text, mid = 70, 600, 300
    frame_t = torch.arange(len(kept), dtype=torch.float32) * (4 / 24)
    src_t = torch.cat([frame_t[i].repeat(r) for i, r in enumerate(kept)])
    sa = text; sb = sa + src_t.numel(); ta = sb + mid; tb = ta + len(kept) * tf
    n = tb + 50
    times = torch.zeros(n); times[sa:sb] = src_t; times[ta:tb] = frame_t.repeat_interleave(tf)
    q, k, v = [torch.randn(1, 4, n, 128, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
    strength, window, falloff, cap, mass_log = 2., .2, .25, 6., -0.4
    out = tri.attention_preserve(q, k, v, times.cuda(), sa, sb, ta, tb, strength, window, falloff, cap, mass_log).float()
    scores = q.double() @ k.double().transpose(-1, -2) / 128 ** .5
    dt = (times[ta:tb, None] - times[None, sa:sb]).abs().double().cuda()
    pen = (strength * (torch.relu(dt - window) / falloff).square()).clamp(max=cap)
    sub = scores[:, :, ta:tb, sa:sb] - pen
    shift = scores[:, :, ta:tb, sa:sb].logsumexp(-1, keepdim=True) - sub.logsumexp(-1, keepdim=True) + mass_log
    biased = scores.clone(); biased[:, :, ta:tb, sa:sb] = sub + shift
    ref = (biased.softmax(-1) @ v.double()).float()
    assert ((out - ref).norm() / ref.norm()).item() < 0.03  # INT8 QK
