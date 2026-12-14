def inspect(path):
    import anndata as ad
    a=ad.read_h5ad(path,backed='r')
    try:
        return {'shape':a.shape,'layers':list(a.layers),'has_raw':a.raw is not None,'obs_columns':list(a.obs),'var_columns':list(a.var)}
    finally: a.file.close()

def curate(path,output):
    import anndata as ad
    import numpy as np
    from scipy import sparse
    a=ad.read_h5ad(path)
    flags=[]
    if 'counts' in a.layers:
        x=a.layers['counts']; v=x.data if sparse.issparse(x) else np.asarray(x)
        if not np.all(np.isfinite(v)&(v>=0)&(v==np.floor(v))): flags.append('INVALID_COUNTS')
    else: flags.append('COUNTS_LAYER_NOT_FOUND')
    if not a.var_names.str.match(r'^ENS[A-Z]*G\d+(\.\d+)?$').all(): flags.append('NON_ENSEMBL_VAR_INDEX')
    if a.X is not None and not sparse.issparse(a.X) and a.X.size and np.count_nonzero(a.X)/a.X.size<.5: a.X=sparse.csr_matrix(a.X)
    a.write_h5ad(output)
    return {'shape':a.shape,'flags':flags}
