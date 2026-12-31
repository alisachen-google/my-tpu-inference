import json
import sys
from collections import Counter
from pathlib import Path

from tree103 import Input, Model


class Simple:
    def arrive(self, *args):
        pass

    def ready(self, *args):
        pass

    def finish(self, *args):
        pass

    def remove(self, item):
        pass

    def before_walk(self):
        pass

    def value(self, v):
        return v.last


if __name__ == "__main__":
    for path in map(Path, sys.argv[1:]):
        c = Counter()
        for g in json.loads(path.read_bytes()):
            m = Model(Input(g), 6614784 // 256, Simple())
            c.update(m.play(True))
        print(path.stem, dict(c))
