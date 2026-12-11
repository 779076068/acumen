from .convert import SKILLS as _CONVERT
from .io import SKILLS as _IO
from .merge import SKILLS as _MERGE
from .statistics import SKILLS as _STATISTICS
from .validate import SKILLS as _VALIDATE

SKILLS = [*_CONVERT, *_VALIDATE, *_MERGE, *_STATISTICS, *_IO]
