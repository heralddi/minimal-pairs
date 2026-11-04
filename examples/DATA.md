# Example data: design notes

25 minimal pairs across five phenomena, five pairs each. Every pair differs by
a single edit (one word substituted, re-inflected, inserted, or deleted), the
edit instantiates the violation the category names, and the two members are
matched in length except where noted. That discipline follows the design
standards of BLiMP (Warstadt et al., 2020) and Marvin & Linzen (2018): if the
bad member is degraded for more than one reason, a model's rejection of it
tells you nothing about which contrast it is sensitive to.

## Categories

**subject_verb_agreement** — agreement attraction: the verb must agree with
the head noun across an intervening PP whose noun bears the opposite number
(*The bridge to the islands was/\*were closed*). Pair 1 is the running example
from Linzen et al. (2016), itself a number-flipped variant of Bock & Miller's
(1991) *the key to the cabinets*; the others are new items in the same
paradigm. Two caveats: pairs 1 and 3 have singular attractors, the
configuration where attraction effects are weakest in humans, and all five
use PP attractors — a fuller suite would also vary relative-clause and
coordination attractors, as in Marvin & Linzen (2018).

**reflexive_binding** — a reflexive must be compatible with its obligatory
local antecedent (Binding Principle A; Chomsky, 1981). Four pairs mismatch
number (*The senators defended themselves/\*himself*), which no variety of
English rescues. Pair 7 mismatches the lexical-semantic gender of *actress*,
as in BLiMP's anaphor gender paradigm; that violation is semantic rather than
syntactic, so the category leans on the number items.

**npi_licensing** — negative polarity items (*ever*, *any*, *anything*,
*yet*) require a downward-entailing licensor (Ladusaw, 1979). The edit swaps
the licensor for a non-licensing counterpart in the same position: *No →
Every*, *not → already*, *None → All*, *Nobody → Everybody*, *Few → Most*.
The last is the sharpest contrast: *few* and *most* are both vague
proportional quantifiers, but only *few* is downward-entailing. NPIs with
free-choice uses are avoided where the frame could rescue them, hence *heard
anything* under an episodic past rather than *ate anything*.

**determiner_noun_agreement** — number concord between a determiner and its
noun, after BLiMP's paradigm of the same name. Pairs 16–17 swap the
determiner (*this paper / \*these paper*); pairs 18–20 re-inflect the noun in
object position or next to a number-neutral past-tense verb (*checked each
answer / \*checked each answers*), so the concord violation is the only one —
re-inflecting a subject noun would smuggle in a subject–verb agreement
violation as well.

**that_trace** — the that-trace effect (Perlmutter, 1971): extraction of an
embedded subject is degraded across an overt complementizer (*Who do you
think (\*that) called the office?*). Two caveats worth knowing. The insertion
makes the bad member one token longer, so raw whole-sentence log-probabilities
favor rejecting it for length alone; per-token normalization (see the README)
is advisable before forced choice on this paradigm. And the effect is
gradient across speakers (Cowart, 1997), so these labels are better read as
"degraded" than as categorical.

## Predictions and scores

`predictions_a.csv` and `predictions_b.csv` are synthetic. No model produced
them; I constructed the two profiles by hand so that the example exercises
every metric the tool reports:

- Model A over-accepts. It accepts four of five that-trace violations, one
  unlicensed NPI (pair 12), one attraction violation (pair 4), and one
  reflexive violation (pair 8) — all `both_accepted` — and rejects one
  acceptable NPI sentence (pair 13, `both_rejected`).
- Model B fixes six of A's failed pairs and regresses on one (pair 17), a
  difference large enough to look meaningful on inspection but not large
  enough to reach significance on 25 pairs (overall p = 0.125).
- The `score` columns are fabricated log-probabilities, roughly scaled by
  sentence length. On pairs 13 and 21 for A and pair 17 for B, the ranking is
  correct while the binary judgments are not, so forced-choice accuracy and
  pair consistency come apart. That difference is a calibration failure, not
  a ranking failure.

## References

- Bock, K. & Miller, C. A. (1991). Broken agreement. *Cognitive Psychology*, 23(1).
- Chomsky, N. (1981). *Lectures on Government and Binding*. Foris.
- Cowart, W. (1997). *Experimental Syntax: Applying Objective Methods to
  Sentence Judgments*. Sage.
- Ladusaw, W. (1979). *Polarity Sensitivity as Inherent Scope Relations*.
  PhD thesis, University of Texas at Austin.
- Linzen, T., Dupoux, E. & Goldberg, Y. (2016). Assessing the ability of LSTMs
  to learn syntax-sensitive dependencies. *TACL*, 4.
- Marvin, R. & Linzen, T. (2018). Targeted syntactic evaluation of language
  models. *EMNLP*.
- Perlmutter, D. (1971). *Deep and Surface Structure Constraints in Syntax*.
  Holt, Rinehart and Winston.
- Warstadt, A. et al. (2020). BLiMP: The benchmark of linguistic minimal pairs
  for English. *TACL*, 8.
