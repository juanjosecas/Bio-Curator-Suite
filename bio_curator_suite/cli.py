import argparse,json,hashlib
from pathlib import Path
from .ingest import ingest,profile,inspect_hdf5
from .semantic import annotate
from .curators import molecules,activity,flag_duplicates,flag_unit_discrepancies

def main():
    p=argparse.ArgumentParser(); p.add_argument('input',type=Path); p.add_argument('--output',type=Path,required=True); p.add_argument('--smiles'); p.add_argument('--value'); p.add_argument('--unit'); p.add_argument('--operator'); p.add_argument('--keys',nargs='+'); p.add_argument('--sheet',default='0'); args=p.parse_args()
    if args.input.resolve()==args.output.resolve(): p.error('Input and output must differ')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    audit={'input':str(args.input),'steps':[]}
    with args.input.open('rb') as f: audit['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    ext=args.input.suffix.lower()
    if ext=='.h5ad':
        from .singlecell import curate
        audit.update(curate(args.input,args.output))
    elif ext in ('.h5','.hdf5'):
        args.output.write_text(json.dumps(inspect_hdf5(args.input),indent=2))
    else:
        raw=ingest(args.input,int(args.sheet) if args.sheet.isdigit() else args.sheet); df=raw.copy(); anns=annotate(profile(raw)); audit['annotations']=[a.model_dump() for a in anns]
        for name,fn in [('molecules',lambda d:molecules(d,args.smiles) if args.smiles else d),('activity',lambda d:activity(d,args.value,args.unit,args.operator) if args.value else d),('duplicates',lambda d:flag_duplicates(d,args.keys) if args.keys else d),('unit_discrepancies',lambda d:flag_unit_discrepancies(d,args.keys) if args.keys and args.value else d)]:
            before=list(df.columns); df=fn(df); assert df[raw.columns].equals(raw); audit['steps'].append({'action':name,'added_columns':[c for c in df if c not in before]})
        df.to_csv(args.output,index=False); audit['rows']=len(df)
    args.output.with_suffix(args.output.suffix+'.audit.json').write_text(json.dumps(audit,indent=2,default=str))
if __name__=='__main__': main()
