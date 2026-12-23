import sys
from tqdm import tqdm as _tqdm


class _LogProgress:
    def __init__(self, iterable, total=None, desc=""):
        self._total = total if total is not None else len(iterable)
        self._iter = iter(iterable)
        self._n = 0
        self._desc = desc
        self._next_pct = 20

    def _report(self):
        pct = self._n / self._total * 100 if self._total > 0 else 100
        if pct >= self._next_pct or self._n == self._total:
            sys.stdout.write(f"{self._desc}, {pct:.0f}% [{self._n}/{self._total}]\n")
            sys.stdout.flush()
            while pct >= self._next_pct:
                self._next_pct += 20

    def __iter__(self):
        return self

    def __next__(self):
        try:
            item = next(self._iter)
            self._n += 1
            self._report()
            return item
        except StopIteration:
            raise

    def update(self, n=1):
        """供以可变步长推进进度的循环使用的手动更新。"""
        self._n += n
        self._report()

    def close(self):
        pass

    def set_description(self, desc):
        self._desc = desc


def tqdm_log(iterable, **kwargs):
    if sys.stdout.isatty():
        kwargs.setdefault("ncols", 100)
        kwargs.setdefault("file", sys.stdout)
        return _tqdm(iterable, **kwargs)
    return _LogProgress(
        iterable,
        total=kwargs.get("total"),
        desc=kwargs.get("desc", ""),
    )
