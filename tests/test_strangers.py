"""Someone who is in the public stranger set must still be learnable."""

import numpy as np

from visagefolio.learning import without_lookalike_identity


def test_identity_of_the_person_is_dropped():
    rng = np.random.default_rng(0)

    def unit(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    me = unit(rng.normal(size=256))
    mine = unit(me + 0.9 * unit(rng.normal(size=(30, 256))))
    crowd = unit(rng.normal(size=(300, 256)))
    neg = np.vstack([crowd[:150], mine[10:], crowd[150:]])
    group = np.concatenate([np.arange(150), np.full(20, 999), np.arange(150, 300)])
    x, g = without_lookalike_identity(neg, group, mine[:10])
    assert len(x) == len(g) == 300 and 999 not in g
