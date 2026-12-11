from .active_sample import SKILLS as _ACTIVE_SAMPLE
from .dedupe import SKILLS as _DEDUPE
from .ingest import SKILLS as _INGEST
from .scan import SKILLS as _SCAN
from .split import SKILLS as _SPLIT
from .stats import SKILLS as _STATS

SKILLS = [*_SCAN, *_INGEST, *_SPLIT, *_STATS, *_DEDUPE, *_ACTIVE_SAMPLE]
