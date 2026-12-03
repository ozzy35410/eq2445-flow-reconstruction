"""Small actual scalar bitstream control; not a competitive image compressor."""
import json
import zlib
import numpy as np


def encode(value,bits,radius,scale=1.,coordinate='raw'):
    if bits not in (4,6,8,12,16) or not np.isfinite(radius) or radius<=0 or not np.isfinite(scale) or scale<=0:
        raise ValueError('Invalid scalar quantizer')
    a=np.asarray(value,dtype=np.float32)
    if not np.isfinite(a).all(): raise ValueError('Nonfinite code')
    radius=float(np.float32(radius)); scale=float(np.float32(scale))
    levels=2**(bits-1)-1; step=radius/levels
    q=np.rint(np.clip(a/scale,-radius,radius)/step).astype(np.int32)
    symbols=(q+levels).astype(np.uint32).ravel()
    # Fixed-width representation is independent of host byte order.
    stream=((symbols[:,None] >> np.arange(bits-1,-1,-1,dtype=np.uint32)) & 1).astype(np.uint8).ravel()
    header=json.dumps(dict(shape=list(a.shape),bits=bits,radius=radius,scale=scale,coordinate=coordinate),separators=(',',':')).encode()
    payload=zlib.compress(np.packbits(stream).tobytes(),6)
    packet=len(header).to_bytes(4,'big')+header+payload
    return packet,dict(packet_bytes=len(packet),header_bytes=4+len(header),payload_bytes=len(payload),
                       nominal_bits=a.size*bits,clipped_fraction=float(np.mean(np.abs(a/scale)>radius)))


def decode(packet):
    n=int.from_bytes(packet[:4],'big'); header=json.loads(packet[4:4+n]); count=int(np.prod(header['shape'])); bits=header['bits']
    binary=np.unpackbits(np.frombuffer(zlib.decompress(packet[4+n:]),dtype=np.uint8))[:count*bits].reshape(count,bits)
    symbols=(binary.astype(np.uint32)*(1 << np.arange(bits-1,-1,-1,dtype=np.uint32))).sum(axis=1).astype(np.int32)
    levels=2**(bits-1)-1
    values=(symbols-levels).astype(np.float32)*(header['radius']/levels)*header['scale']
    return values.reshape(header['shape']),header
