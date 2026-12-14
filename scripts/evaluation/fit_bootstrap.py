import os
import sys
from pathlib import Path

from shared import FORMAL, text_hash

def archive():
    sys.path.insert(0,str(FORMAL.resolve()))
    os.environ.update(REQALIGN_P2_CACHE=str((FORMAL/"formal/fair_recovery_20261113_090226/fit.sqlite3").resolve()),
                      REQALIGN_P2_IMMUTABLE="1",REQALIGN_FORMAL_BOUNDED="1",
                      REQALIGN_CODET5_PATH=str(Path(
                          "models/snapshots/2b92f36e2782341a50551759fdba0dd15e821f99").resolve()))
    import data
    import run
    return data,run

def row_key(row_id):
    return text_hash(row_id)
