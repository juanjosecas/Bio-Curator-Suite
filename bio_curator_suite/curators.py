import math,re
import pandas as pd
import pint
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize as std

def add(df,name,values):
    if name in df: raise ValueError(f'Output column collision: {name}')
    df[name]=values

def molecules(df,col):
    out=df.copy(); rows=[]
    for value in out[col]:
        try:
            mol=Chem.MolFromSmiles(str(value))
            if mol is None: raise ValueError()
            mol=std.FragmentParent(mol); mol=std.Uncharger().uncharge(mol)
            mol=std.TautomerEnumerator().Canonicalize(mol)
            key=Chem.MolToInchiKey(mol)
            flag='UNDEFINED_STEREO' if any(str(x.specified)=='Unspecified' for x in Chem.FindPotentialStereo(mol)) else ''
            rows.append((Chem.MolToSmiles(mol),key,key[:14],flag))
        except Exception: rows.append((None,None,None,'INVALID_STRUCTURE'))
    for name,values in zip(['std_smiles','inchikey_27','inchikey_14','structure_flag'],zip(*rows) if rows else [[],[],[],[]]): add(out,name,list(values))
    return out

def activity(df,value,unit=None,operator=None):
    out=df.copy(); ureg=pint.UnitRegistry(); rows=[]
    for _,r in out.iterrows():
        try:
            m=re.fullmatch(r'\s*(<=|>=|<|>|=|≤|≥)?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*',str(r[value]))
            if not m: raise ValueError()
            inline=m[1]; explicit=str(r[operator]).strip() if operator and pd.notna(r[operator]) else None
            if inline and explicit and inline!=explicit: raise ValueError()
            op=(inline or explicit or '=').replace('≤','<=').replace('≥','>=')
            if op not in ['<','>','<=','>=','=']: raise ValueError()
            units=str(r[unit]).strip() if unit and pd.notna(r[unit]) else m[3]
            if m[3] and units!=m[3]: raise ValueError()
            units=units.replace('µ','u').replace('μ','u')
            if units not in ['M','mM','uM','nM','pM','fM']: raise ValueError()
            molar=ureg.Quantity(float(m[2]),units).to('molar').magnitude
            if not math.isfinite(molar) or molar<=0: raise ValueError()
            p=-math.log10(molar); flag='OUTSIDE_HEURISTIC_RANGE' if not 2<=p<=12 else ''
            rows.append((molar,p,{'<':'>','>':'<','<=':'>=','>=':'<=','=':'='}[op],flag))
        except Exception: rows.append((None,None,None,'INVALID_ACTIVITY_OR_UNIT'))
    for name,values in zip(['activity_M','pactivity_calc','pactivity_relation','activity_flag'],zip(*rows) if rows else [[],[],[],[]]): add(out,name,list(values))
    return out

def flag_duplicates(df,keys):
    out=df.copy(); valid=out[keys].notna().all(axis=1); add(out,'duplicate_flag',valid & out.duplicated(keys,keep=False)); return out

def flag_unit_discrepancies(df,keys,tolerance=.05):
    out=df.copy(); flags=pd.Series(False,index=out.index)
    for _,group in out.groupby(keys,dropna=True):
        vals=group.loc[group.pactivity_relation.eq('='),'pactivity_calc'].dropna()
        for i,v in vals.items():
            if any(abs(abs(v-w)-k)<=tolerance for w in vals for k in (3,6)): flags.loc[i]=True
    add(out,'possible_unit_error',flags); return out
