import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

import tempfile
import app.db

# Tests never touch the real inspection records.
app.db.DB_PATH = Path(tempfile.mkdtemp()) / "qc.db"
