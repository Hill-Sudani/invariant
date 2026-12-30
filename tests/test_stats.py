from invariant.stats import answer, divergence, wilson
def row(t, s=None): return {"tokens": t, "sha": s or [f"{i}:{x}" for i, x in enumerate(t)]}


def test_wilson_known_values(): assert wilson(0, 512) == [0.0, 0.7] and wilson(50, 100) == [40.4, 59.6]
def test_answer_stops_at_the_end_marker(): assert answer([1, 2, 151645, 9]) == [1, 2, 151645] and answer([1, 2]) == [1, 2]


def test_divergence_counts():
    alone = {0: row([1, 2, 3]), 1: row([1, 2, 3]), 2: row([1, 151645, 3]), 3: row([1, 2, 3])}
    other = {0: row([1, 2, 3]),                             # identical
             1: row([1, 5, 3], ["0:1", "x", "y"]),          # changes at token 1: later vectors must not count
             2: row([1, 151645, 9]),                        # changes only after the end marker: the user sees nothing
             3: row([1, 2, 3], ["0:1", "z", "2:3"])}        # same text, one vector with other bits
    d = divergence(alone, other)
    assert (d["answers_changed"], d["texts64_changed"], d["requests_with_any_logit_changed"], d["vectors"], d["vectors_same_bits"], d["first_change_p50"]) == (1, 2, 3, 11, 8, 1)
