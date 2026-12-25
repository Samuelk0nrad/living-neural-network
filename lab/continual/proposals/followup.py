"""Fresh autonomous tests of longer proposal labels and the strongest fixed-state reranking diagnostic."""

from ..trust import scoring
from . import controller, horizon, native, rerank, spec

START = 230000
RANKER = "residual-ordinary"
PRIMARY = rerank.SOURCES
RESCORED = tuple("rescore-" + key for key in PRIMARY)
CASES = (*PRIMARY, *RESCORED, *horizon.CASES)
FIELDS = native.FIELDS + native.EXTRA


def seeds(init):
    first = START + spec.FITS.index(init) * 8
    return range(first, first + 8)


def load(init, name):
    if name in PRIMARY:
        return controller.load(init, name)
    if name in RESCORED:
        key = name.removeprefix("rescore-")
        source, digest = controller.load(init, key)
        rule, fp = rerank.load(init, RANKER)
        net = scoring.Controller(source.rank.net, rule)
        return controller.Controller(net, key, source.weights), scoring.key(digest, name, fp)
    if name in horizon.CASES:
        _, key = horizon.CASES[name]
        w, digest = horizon.load(init, name)
        return controller.Controller(spec.rank(init)[0], key, w), digest
    raise ValueError("Unknown selector or target")


def calls(case):
    return 5000


STUDY = native.Study(spec.CACHE / "followup", spec.DATA / "followup.npz", CASES, seeds, load, calls, details=True)
read = STUDY.read

if __name__ == "__main__":
    STUDY.main(__doc__)
