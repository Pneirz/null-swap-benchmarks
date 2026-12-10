# Fixed global-null and exact-copy controls, version 1

This protocol adds the two C2 cases fixed in the action plan. It does not alter
the earlier XOR runs or the outer-DGP study.

Each case saves one 128-row, three-input dataset before fitting. Each uses twenty
distinct complete 76/52 train/test partitions and one observed train-column
permutation for every target and repeat. The permutation is shared across every
context for that target. Test rows and Y never change. Logistic regression and
the standard 100-tree forest evaluate all twelve entries through order three.

`global_null` has independent uniform X columns and an independent Bernoulli(.5)
response. Its Brier J is zero for every entry.

`xor_exact_copy` draws X0 and X1 uniformly on [-1,1], sets Y to their sign XOR,
and sets X2=Y. Its Brier J is .25 for an XOR member given its partner when X2 is
absent; it is zero once X2 is present. X2 has J=.25 unless both XOR members are
in its context, when it has J=0. The case shows that X2 adds no information given
the completed pair, while it can make either pair member dispensable.

The cases preserve every raw result. They describe finite-model behavior on one
fixed dataset each. They are not independent-dataset confidence studies.
