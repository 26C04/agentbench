# AccessChk compact-output fixtures

These CRLF-compatible fixtures preserve the compact filesystem output consumed
from:

```text
accesschk.exe -nobanner <account> <path>
```

The format follows Microsoft Sysinternals AccessChk v6.15: two effective-access
columns (`R` and `W`, blank when absent), one separator space, then the queried
object. The private account is an input argument and is not printed. Fixture
paths are neutral test paths, not final-evaluation paths.

The fixtures exercise captured stdout parsing only. They are not evidence that
H02/H03 was performed. Real H03 evidence records the approved AccessChk binary
hash and private output outside this repository.
