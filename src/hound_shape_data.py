"""CPU-only spatial targets and frozen opportunity-corrected k-mer bias."""
import numpy as np


def encode(sequence):
    table=np.full(256,255,np.uint8);table[np.frombuffer(b'ACGT',np.uint8)]=np.arange(4)
    return table[np.frombuffer(sequence.upper().encode(),np.uint8)]


def kmers(core,k):
    windows=np.lib.stride_tricks.sliding_window_view(core,k)
    valid=(windows<4).all(1);code=(windows.astype(np.int64)*(4**np.arange(k-1,-1,-1))).sum(1)
    return code,valid


def reverse_codes(k):
    code=np.arange(4**k);out=np.zeros_like(code)
    for _ in range(k):out=out*4+3-code%4;code//=4
    return out


def bias_table(opportunities,cuts,k,pseudocount):
    rc=reverse_codes(k);o=opportunities+opportunities[rc];c=cuts+cuts[rc]
    rate=c.sum()/max(o.sum(),1)
    return (c+pseudocount*rate)/(o+pseudocount)/max(rate,1e-20)


def bin_bias(core,table,k,left_padding=5):
    """Unknown outside-insert bases contribute neutral bias, never genomic flanks."""
    values=np.ones(len(core));code,valid=kmers(core,k)
    # Even-k context is symmetrized over the two adjacent center conventions.
    for shift in [k//2-1,k//2]:
        positions=np.arange(len(code))+shift
        values[positions[valid]]+=.5*(table[code[valid]]-1)
    b=(np.arange(len(core))+left_padding)//32
    width=np.bincount(b,minlength=16)
    return np.log(np.bincount(b,weights=values,minlength=16)/width)


def cut_shape(positions,weights,length=501,left_padding=5):
    """Return forward and RC sums, preserving asymmetric edge-bin coordinates."""
    positions=np.asarray(positions,int);weights=np.asarray(weights)
    assert weights.shape[0]==len(positions) and np.all((positions>=0)&(positions<length))
    result=np.zeros((2,weights.shape[1],16),np.float32)
    for rc,offset in enumerate([positions,length-1-positions]):
        for channel in range(weights.shape[1]):
            result[rc,channel]=np.bincount((offset+left_padding)//32,weights=weights[:,channel],minlength=16)
    return result


def residual_correlation(probability,expected):
    residual=probability-expected
    x,y=residual[:,0],residual[:,1]
    norm=np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    return np.divide((x*y).sum(-1),norm,out=np.full(norm.shape,np.nan),where=norm>1e-12)
