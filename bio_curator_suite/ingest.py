from pathlib import Path
import pandas as pd

def ingest(path, sheet=0):
    path=Path(path)
    ext=path.suffix.lower()
    if ext in ('.xlsx','.xls'):
        return pd.read_excel(path,sheet_name=sheet)
    if ext in ('.csv','.tsv'):
        return pd.read_csv(path,sep='\t' if ext=='.tsv' else ',')
    raise ValueError(f'Not a tabular format: {ext}')

def profile(df):
    return [{'name':str(c),'dtype':str(df[c].dtype),'samples':df[c].dropna().astype(str).head(10).tolist(),'missing':int(df[c].isna().sum())} for c in df]

def inspect_hdf5(path):
    import h5py
    with h5py.File(path,'r') as f:
        result={}
        def visit(name,obj):
            if isinstance(obj,h5py.Dataset):
                result[name]={'shape':obj.shape,'dtype':str(obj.dtype)}
        f.visititems(visit)
    return result
