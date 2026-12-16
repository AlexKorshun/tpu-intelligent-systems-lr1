"""Update only local MLflow file locations in an unpacked copy."""
import sqlite3
from pathlib import Path
assert Path('mlflow.db').is_file()
with sqlite3.connect('mlflow.db') as db:
    for eid, in db.execute("SELECT experiment_id FROM experiments WHERE name='lr1'").fetchall():
        home=Path('mlruns',str(eid)).resolve()
        for rid, in db.execute('SELECT run_uuid FROM runs WHERE experiment_id=?',(eid,)).fetchall():
            folder=home/rid/'artifacts'
            assert (folder/'results.jsonl').is_file()
            db.execute('UPDATE runs SET artifact_uri=? WHERE run_uuid=?',('file:'+folder.as_posix(),rid))
        db.execute('UPDATE experiments SET artifact_location=? WHERE experiment_id=?',('file:'+home.as_posix(),eid))
