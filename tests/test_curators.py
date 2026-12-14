import pandas as pd
import pytest
from bio_curator_suite.curators import activity,molecules

def test_activity():
    raw=pd.DataFrame({'v':['>10000','10','0'],'u':['nM','uM','nM']})
    out=activity(raw,'v','u')
    assert out.pactivity_calc.iloc[0]==pytest.approx(5)
    assert out.pactivity_relation.iloc[0]=='<'
    assert out.pactivity_calc.iloc[1]==pytest.approx(5)
    assert pd.isna(out.pactivity_calc.iloc[2])
    assert out[raw.columns].equals(raw)

def test_molecule():
    raw=pd.DataFrame({'s':['CC[NH3+].[Cl-]','invalid']})
    out=molecules(raw,'s'); assert out.std_smiles.iloc[0]=='CCN'; assert out.structure_flag.iloc[1]=='INVALID_STRUCTURE'
