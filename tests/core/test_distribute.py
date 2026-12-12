from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from scml.common import distribute


@settings(max_examples=500, deadline=None)
@given(
    q=st.integers(0, 200),
    n=st.integers(1, 12),
    mx=st.integers(1, 40),
    equal=st.booleans(),
    concentrated=st.booleans(),
    allow_zero=st.booleans(),
)
def test_distribute_respects_mx_and_preserves_the_capped_total(q, n, mx, equal, concentrated, allow_zero):
    lst = distribute(q, n, mx=mx, equal=equal, concentrated=concentrated, allow_zero=allow_zero)
    assert len(lst) == n
    assert all(0 <= v <= mx for v in lst), lst
    assert sum(lst) == min(q, mx * n)


@settings(max_examples=200, deadline=None)
@given(q=st.integers(0, 200), n=st.integers(1, 12), equal=st.booleans(), allow_zero=st.booleans())
def test_distribute_without_mx_preserves_the_total(q, n, equal, allow_zero):
    lst = distribute(q, n, equal=equal, allow_zero=allow_zero)
    assert len(lst) == n and sum(lst) == q and min(lst) >= 0
