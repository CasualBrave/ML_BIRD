"""CPU-only pixel validation for color_test.py. No model code runs.
Usage: python -B audit_pixels.py --repo PATH/ML_BIRD --data PATH/ML_BIRD_V2 --script PATH/color_test.py
Prints JSON to stdout. No images, predictions or personal data are written.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np
from PIL import Image

def parse():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('repo', 'data', 'script'):
        p.add_argument('--' + arg, required=True, type=Path)
    p.add_argument('--predictions', type=Path, help='Optional completed color_predictions.npz')
    return p.parse_args()

def audit(a):
    # run_name is not __main__, so this invokes only the data and transform definitions.
    original = sys.argv[:]
    sys.argv = [str(a.script), '--repo', str(a.repo), '--data', str(a.data),
                '--eupe', '.', '--out', str(Path(__file__).resolve().parent)]
    try:
        mod = runpy.run_path(str(a.script), run_name='pixel_audit')
    finally:
        sys.argv = original
    assert 'torch' not in sys.modules
    label = ['no_R','no_G','no_B','rot_control','rot_plus120','rot_minus120','shuffle8','tint_true','tint_other']
    assert mod['vnames'] == [k+'_'+scene for k in label for scene in ('same','cross')]
    rows, donors, bank = mod['rows'], mod['donors'], mod['bank']
    train = np.array([i for i, d in enumerate(donors) if d['split']=='train'])
    assert train.size == 339
    rgb = np.array([bank[z].mean((0,1), dtype=np.float64) for z in train])
    species = np.array([donors[z]['y'] for z in train])
    luma = np.array([.299,.587,.114])
    def uv(rgb):
        y = np.einsum('...c,c->...', rgb, luma)
        return (rgb[...,2]-y)/1.772 + 1j*(rgb[...,0]-y)/1.402
    centers = np.array([uv(rgb[species==k]).mean() for k in range(20)])
    estimated = mod['proto'][:,0]+1j*mod['proto'][:,1]
    center_error = float(np.abs(centers-estimated).max())
    assert center_error < 2e-6
    # An independent complex-plane rotation gives the unrounded target. Enforce
    # the shared gamut constraint with the tightest RGB channel bound.
    def reference(y, chroma):
        inverse = []
        scale = np.ones_like(y)
        for q in chroma:
            dr = 1.402*q.imag
            db = 1.772*q.real
            dg = -(.299*dr + .114*db)/.587
            inverse.append((dr,dg,db))
            for dc in (dr,dg,db):
                bound = np.where(dc>0,255-y,y)
                ratio = np.divide(bound, np.abs(dc), out=np.ones_like(y), where=np.abs(dc)>1.e-10)
                np.minimum(scale, ratio, out=scale)
        for triplet in inverse:
            yield np.stack([y + scale*v for v in triplet],axis=-1)
    # Sorting packed (block, RGB triplet) values tests joint histograms, not
    # just channel marginals. Hidden pixels are excluded independently.
    rr, cc = np.indices((512,512))
    block_id = ((rr//8)*64+cc//8).astype(np.uint64)
    def packed(img,vis):
        p = img[vis].astype(np.uint64)
        return np.sort((block_id[vis]<<24)+(p[:,0]<<16)+(p[:,1]<<8)+p[:,2])
    ids = [next(i for i,r in enumerate(rows) if r['y']==k) for k in range(20)]
    rmax = {k:0. for k in [*label[3:6],*label[7:]]}
    ymax = dict(rmax)
    fg_total = visible_total = 0
    masked_changed = shuffled_changed = 0
    channel_change = [0.,0.,0.]
    for i in ids:
        row = rows[i]
        views = mod['build'](i)
        with Image.open(a.data/row['crop']) as image:
            image = np.asarray(image.convert('RGB'))
        with Image.open(a.data/row['mask']) as m:
            mask = np.asarray(m.convert('L'))!=0
        vis = ~mask
        assert len(views)==18
        assert min(mask.sum(),vis.sum()) > 0
        for x in views:
            assert x.dtype==np.uint8 and x.shape==(512,512,3)
            masked_changed += np.count_nonzero(np.any(x[mask]!=image[mask],axis=1))
            fg_total += mask.sum()
        assert masked_changed==0
        s = row['y']
        t = row['cross_y']
        assert s!=t
        for k,side in enumerate(('same','cross')):
            source_index = row[side]
            assert donors[source_index]['split']=='test'
            assert donors[source_index]['y']==(s if k==0 else t)
            source = bank[source_index]
            colors = source[vis].astype(np.float64)
            y = np.einsum('...c,c->...',colors,luma)
            visible_total += vis.sum()
            for ch in range(3):
                result = views[2*ch+k][vis]
                assert np.count_nonzero(result[:,ch])==0
                for p in set(range(3))-{ch}: assert np.array_equal(result[:,p],colors[:,p])
                channel_change[ch] += float(np.sum(colors[:,ch]*luma[ch]))
            q = uv(colors)
            ops = [([3,4,5], [q*np.exp(1j*np.deg2rad(deg)) for deg in (0,120,-120)]),
                   ([7,8], [centers[s],centers[t]])]
            for indexes, values in ops:
                for condition, expected in zip(indexes,reference(y,values)):
                    c = label[condition]
                    actual = views[2*condition+k][vis].astype(np.float64)
                    e = float(np.max(np.abs(actual-expected)))
                    l = float(np.max(np.abs(np.einsum('...c,c->...',actual,luma)-y)))
                    rmax[c] = max(rmax[c],e)
                    ymax[c] = max(ymax[c],l)
                    assert e < .501 and l < .501, (i,c,e,l)
            shuffled = views[12+k]
            assert np.array_equal(packed(source,vis),packed(shuffled,vis))
            shuffled_changed += np.count_nonzero(np.any(source[vis]!=shuffled[vis],axis=1))
    summary = {'script_sha256':hashlib.sha256(a.script.read_bytes()).hexdigest(),
       'sampling':'First test row, in manifest order, for each species', 'test_row_positions':ids,
       'species':20,'backgrounds_per_photo':2,'interventions':9,'rgb_composites':360,
       'foreground_pixel_checks':int(fg_total),'changed_foreground_pixels':int(masked_changed),
       'max_train_centroid_difference':center_error,
       'max_abs_luma_error_8bit':ymax,'max_abs_RGB_error_vs_real_valued_reference':rmax,
       'channel_zero_and_remaining_intact':True,
       'mean_luma_decrease_R_G_B_over_visible_pixels':[float(v/visible_total) for v in channel_change],
       'local_visible_RGB_histograms_identical':True,
       'fraction_visible_pixels_that_changed_on_shuffling':float(shuffled_changed/visible_total)}
    if a.predictions:
        with np.load(a.predictions,allow_pickle=False) as archive:
            assert list(archive['views'])==mod['vnames']
            for key in ['models','methods','seeds']:
                assert np.array_equal(archive[key],mod['h'][key])
            assert np.array_equal(archive['index'],mod['ids']) and np.array_equal(archive['labels'],mod['y'])
            p=archive['prediction']
            assert p.shape==(2,4,3,18,2802) and p.dtype==np.uint8 and p.max()<20
            summary['predictions_shape_checked']=list(p.shape)
    return summary
if __name__=='__main__':
    print(json.dumps(audit(parse()),indent=2))
