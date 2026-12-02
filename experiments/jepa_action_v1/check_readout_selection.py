"""Run: python check_readout_selection.py. No simulator or torch import."""
import numpy as np
from calibrate_readouts import self_check
from diagnose_effects import select_train_ridge

self_check()
rng=np.random.default_rng(42)
x=rng.normal(size=(8,3,4,64))
y=x@rng.normal(size=(64,3))
records=[dict(group=str(i//4)) for i in range(8)]
ridge,rows=select_train_ridge(x,y,records)
assert len(rows)==5 and ridge in (.001,.01,.1,1.,10.)
assert all(len(row['folds'])==2 for row in rows)
for row in rows:
 for fold in row['folds']:
  assert fold['group'] not in fold['training_groups']
try:
 select_train_ridge(x,y,[dict(group='same') for _ in records])
except ValueError:
 pass
else:
 raise AssertionError('Single-group selection should be rejected')
print('Train-group exclusion and ridge selection checks passed')
