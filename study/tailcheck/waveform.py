"""Compare production generator with independent construction at fixed probes.
The midpoint observations are varied numeric inputs, not initial test observations.
"""
from pathlib import Path
import sys
import numpy as np
import replay

if __name__=='__main__':
    assert __debug__
    code,phase_dir=map(Path,sys.argv[1:])
    sys.path.insert(0,str(code))
    from phase import wave
    for t in (4,2):
        with np.load(phase_dir/f'mid{t}.npz') as z:
            probes=z['obs'].astype(float)
        assert len(probes)==512
        for j,x in enumerate(probes):
            s=1400000+t*10000+j
            c=wave(t,s,x,False)
            i=wave(t,s,x,True)
            np.testing.assert_array_equal(c,replay.proposals(t,s,x))
            np.testing.assert_array_equal(i,replay.proposals(t,s,x,True))
            np.testing.assert_array_equal(i[:,:14],c[:,:14])
            assert np.all(np.any(i[:,15:]!=c[:,15:],axis=(1,2)))
            fresh=(s<<32)+0x46424532
            np.testing.assert_array_equal(wave(t,fresh,x,False),replay.proposals(t,fresh,x))
        print('OK task',t,'probe observations',len(probes),'plans',len(probes)*24*3)
