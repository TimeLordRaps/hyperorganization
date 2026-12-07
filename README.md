# hyperoptimization

Optimization as a self-closing process: existence, freedom, corrigibility and renewal, and the exchange of freedom among parties who see only parts of the world, without money.

**Status, 2026-10-11.** `0.1.0.dev0`. Standard library only, Python 3.10 or later. Every result carries one of the family's tags: `[FORM]` checked exactly, `[FRAME]` holds in stated assumptions, `[HYPER]` a proposal nothing here witnesses, `[OPEN]` unresolved. Nothing here shows that reality adheres to any of it.

## What it is

A toolkit of small finite models for one question: when does a system that wants to persist, is free to act, can be corrected and can renew itself end up under a *single optimal law*, and what does that law look like from the inside?

The starting point is Tyler Roost's, quoted in full in [PROVENANCE.md](PROVENANCE.md), in four messages: the first three ask for the optimal law and what falls out of free will, existence, corrigibility and renewal ([L0_viability.hm](L0_viability.hm)); the fourth asks how deals are made once there is no money, with information asymmetric between the parties ([L1_exchange.hm](L1_exchange.hm), [DESIGN.md](DESIGN.md) §14). Short form: the optimality is "the self-limiting lawful structure that itself is law bound by the optimality"; it "may converge from many simulated law structures"; and there should be "no monetary construction". The answer this package gives, in one paragraph, is in [DESIGN.md](DESIGN.md) §2; the numbered results with their proofs or oracles are §3 to §9.

## Run it

    pip install -e .
    python -m hyperoptimization               # the report: computed numbers, then what is not established
    python -m hyperoptimization decisions     # the decision ledger, as DECISIONS.md
    python -m pytest                          # verbose, per-test timeout, slowest ten listed

The tests are run verbose with a 60 second per-test timeout (`pyproject.toml`), because a quiet suite hides which test is slow or stuck.

    pip install -e ".[dev]"                   # adds sympy (the quantum reference oracle), ruff and build
    python scripts/differential_oracles.py    # the package against five independent reference implementations
    python scripts/check_rival_exhaustive.py  # every ranking profile of four parties against the definitions (minutes)
    python scripts/check_standing_exhaustive.py  # the same for the facts about a start: loops, ladders, wealth starts (two minutes on four cores)

The five reference implementations in `scripts/oracle_*.py` (footprint and quorum, exact quantum values, the price test, top trading cycles, envy and the dial) were written by subagents from a written specification, without sight of this package (the last one's specification is kept in `validation/`), and each stage is killed at a deadline and reported as unknown if it does not finish. Agreement shows that implementation slips of the kinds sampled are caught. It does not show the definitions are right, because both were written from the same text (`TECHNICAL_DEBT.md`, HO-024). One earlier reference, built on sympy's simplex, was dropped because it hangs for some hash seeds and returned points that violate its own constraints (HO-025; `scripts/probe_sympy_lpmax.py` reproduces it).

## What is in it

| module | what it computes | oracle the tests hold it to |
|---|---|---|
| `quorum` | `T(x)` = P(at least `q` of `m` seats compromised); its single unstable fixed point; duality; flow | enumeration of every outcome; Sturm's theorem in rationals; a float grid |
| `loop` | a body overseen by bodies of its own kind, with overseers who command or only veto; critical pressure; the ghost delay | an exact identity in dual variables; a direct scan of the defining ratio; exact fixed-point counts either side |
| `renewal` | life of a body whose seats are attacked and repaired, repair only while it holds | three independent solvers; numerical limits |
| `viability` | the viability kernel, ranks, the greatest sustaining law, exemption, corrigibility, convergence from many laws; self-maintenance as a greatest fixed point (the kernel is the union of the sets that support themselves; the inductive reading is empty) | every law and every start on random games; independent minimax and reachability; every subset of every sampled game |
| `knowledge` | what a participant who sees part of the game can certify (what it cannot see it treats as unsafe); what pooling the knowledge of parties unlocks, which exists only across a border between territories; the smallest knowledge a permission needs | an independent value iteration; every subset of every sampled game; the sets that support themselves |
| `comprehension` | a decision's footprint (what it rests on and what rests on it) and what it asks of the people deciding: the fewest who between them understand it, the attendance at which whoever comes does, the people who cannot be left out, the entry barrier and its price in capture resistance | brute force over every group of people on small instances; an independent closure; Condorcet's jury theorem in exact rationals |
| `deals` | a deal as a vector and not a price: the freedom an opening of the law allows, the freedom it enables, and the dimensions along which it coheres with lawful existence; dominance; what a linear price can and cannot select (and a check anyone can run on the answer); why coherence cannot be bought; who gains; admission (coherent and understood) | every law of small games by brute force; an independent integer value iteration; exact linear programs whose certificates are checked |
| `entangled` | entangled decisions, exactly: common-interest games (everyone wins or loses together) with private inputs and no communication; the best classical strategy against measurements on a shared entangled state, in exact Gaussian rationals; the limits (a product state never wins more, no output depends on another's input, one use consumes the state, a PR box is beyond quantum) | enumeration of every deterministic strategy; a dense matrix oracle; the analytic CHSH correlators; Tsirelson's bound on every sampled strategy |
| `rival` | an exchange of rival freedoms, as indivisible goods held one to a party, without money: top trading cycles; individual rationality, Pareto efficiency, the strict core and truthfulness checked from their definitions; an audit each party can run from its own ranking and a public record; rankings from private weights on a good's vector, so a swap no common price can see is made; how far the starting allocation decides | brute force over every rearrangement of the goods and every coalition; every ranking profile of up to three parties, all four-party profiles in a long run; an independent reference written from a specification |
| `standing` | what a start gives, whoever made it: the envy graph (an agent envies another whose good it ranks above its own); trade is possible exactly when envy has a loop, which is exactly when the start is not Pareto efficient; a start with no loop is a pecking order, a ladder; a start made by letting the wealthiest pick first is a ladder that top trading cycles leaves where it is; and a dial, exact in rational arithmetic, from the rankings a common price induces to private ones, which shows that trade without money needs a difference in the direction of what agents value and not in its strength | brute force over every start and every profile of two and three agents and every order of the agents; seeded markets of four and five; hand-derived worked examples |
| `surprisal` | prices as bits; gate cost; the probability a gate is taken, bracketed; the gap a common principal opens | inclusion–exclusion; hyperethics' own numbers through a golden file |
| `entrenchment` | protection as the weakest link; authority height; cycles; the phase of a dependency graph with many governors, and its cores | independent shortest-path search; every governance graph on up to five rules; the longest walk on every digraph on up to four nodes |
| `family` | the family's recorded citations, dependencies and imports read as reliance, with the phase of each repository under five views; a second record from hyperstratum's live scan; the declared open items and what they are about, by wording | two recorded snapshots of hyperstratum; definitions that share no code with `entrenchment`; a keyword table fixed before the items were read |
| `ordinal` | Cantor normal form below ε₀; Goodstein sequences with an ordinal for every term | an independent valuation; hand-worked terms |
| `decisions` | 32 decisions: choice, what was not chosen, what a witness should see, what would refute it, and an executable check for 26 of them | each check, and each of its failure clauses, is broken on purpose in the tests and must then fail |
| `report` | one page of computed numbers and the open obligations | numbers pinned by value |

## How to read a result

`Verdict` has no truth value; `if verdict:` raises. `HOLDS_IN_MODEL` means checked against one finite structure, one parameter set or one grid, and it records the numbers it read as `evidence`. `FAILS_IN_MODEL` must name its counterexample, and one counterexample settles a universal claim. A passing suite is evidence about the cases it ran. Every property test also asserts that its sample was not empty.

## Why there is no money

A price is the surprisal of a compromise, `bits(p) = -log2 p`. Probabilities of independent events multiply and bits add, so hyperethics' cover search is unchanged: the cheapest cover of a gate is its most probable way in, and the probability of taking the gate lies between `2^-cost` and `N * 2^-cost` for `N` minimal covers. A stake is how many independent attempts a prize attracts, in `log2`. Where compromises are not independent, `additivity_gap` says by how many bits the price is overstated.

## Exchange without money

A price turns a deal into one number. Six small models say what replaces it, each exact on the cases it enumerates.

* **What is exchanged is a certificate** (`knowledge`). What a party cannot see it must treat as unsafe, so what it can certify as permitted is a part of the greatest law, and it grows as the party learns. Pooling the views of parties that each hold a territory certifies more than the parts only where the territories touch (and not everywhere they touch): two hamlets that each shelter in the other in a storm cannot certify their own safe moves alone and can together. A certificate is a set of situations that supports itself, which anyone can check; a number cannot be checked for safety.
* **Understanding gates deciding** (`comprehension`). The footprint of a decision is what it rests on together with what rests on it, to any depth. The decision is makeable only if the people deciding between them understand it; the required quorum is the larger of a majority of the pool and the attendance at which whoever comes understands everything; the barrier to entry is a share of the footprint, and a smaller body is cheaper to capture, so the barrier is paid for in bits of capture resistance.
* **A deal is a vector** (`deals`): the freedom it allows, the freedom that enables, and four dimensions along which it coheres with lawful existence. Within lawful existence, given non-rival permissions, nothing competes (the greatest corrigible law is best in every coordinate), a price is blind to the balanced deal where options do compete, and no finite price on lawfulness outweighs a large enough lawless opening: coherence is a constraint, not a currency.
* **Entangled decisions** (`entangled`). In games where everyone wins or loses together and no one can talk, a shared entangled state beats every classical strategy by exact amounts (three parties, the GHZ game after Greenberger, Horne and Zeilinger: 3/4 to 1; two parties, the Mermin–Peres magic square: 8/9 to 1; two parties, the CHSH game after Clauser, Horne, Shimony and Holt, in which each receives a bit and they win when the XOR of the bits they give equals the AND of the bits they received: 3/4 to 577/676), for a GHZ-type state with the standard measurements its value is a formula in its degree of entanglement (1/2 + (sin 2t)/2), it carries no message, and one use consumes it.
* **When a freedom can run out** (`rival`). For indivisible goods, one to a party, with strict private rankings, top trading cycles exchanges them with no money so that nobody ends below where they began, no group can do better among itself, and no party gains by misreporting; each is checked from its definition on every ranking profile of two and three parties (all four-party profiles in a long run outside the suite) and by sample beyond. Each party can audit the outcome from its own ranking and a public record of the cycles, and two goods of equal worth at any common price are swapped by parties who weigh their coordinates differently, so the gain is in the private weights and no price shows it. What each party ends with is decided by the starting allocation, which nothing here derives (D31). This is an extension of mine: your message asked for deals that are exclusively win-win, and this is the case where that needs a rule.
* **What a start gives** (`standing`). Your statement that there is no uniform start, and that the way to a future without money has to be extrapolated from the present world (quoted in [PROVENANCE.md](PROVENANCE.md)), makes the start an input, whoever made it. From any start an exchange by rankings alone moves someone exactly when envy has a loop (an agent envies another whose good it ranks above its own); the rest is a ladder, a pecking order in which each holds its favourite of what those before it left. A start made by letting the wealthiest pick first is such a ladder, and top trading cycles leaves it where it is: abolishing money while keeping holdings freezes it wherever rankings agree. What thaws it is a difference in the direction of what agents value: on a dial from the price's rankings to private ones, some goods and some start trade exactly when the agents' weights are neither all equal nor all along the price (nothing at the price alone, nothing with one coordinate), at exact rational settings that can open and close again as the dial rises. What it does not show is how to unfreeze a ladder any other way, or what status is when tastes depend on what others hold (D32, HO-030).

## What it does not show

Written down in [DESIGN.md](DESIGN.md) §11 and, one by one with what would resolve each, in [DECISIONS.md](DECISIONS.md). The ones that matter most:

* A viability kernel is persistence, not goodness. The greatest law permits some stable arrangements a participant would call tyranny. Why the law that preserves existence should be called optimal is the family's open GC-5.
* The loop thresholds are mean-field. Positive association between compromises makes them upper bounds when the quorum is above the mean; how large the correction is on a real graph is not computed.
* That physical reality adheres to such a structure is a proposal, with a stated form of refuter, and no witness.
* Win-win holds here by construction for the permissions modelled, which are not rival, and a gain is a permission nobody could certify before. For rival freedoms the weak form that survives, that nobody ends below where they began, is checked for indivisible goods under strict rankings (D31). Ties in the rankings, parties who want several goods and tastes that depend on others are not modelled, and who holds what at the start is given and not derived (D30, D31); your statement that it cannot be drawn uniformly and has to be extrapolated from the present is the question `standing` begins on (D32).
* Understanding is a set handed in; nothing measures it, and whoever certifies understanding holds the gate (D29). That institutional decisions can be entangled in the physical sense is a proposal with no witness (D28).
* That this closes the family's open items is untested, and the first passes do not support it. Of 122 declared open items (116 lines tagged `[OPEN]` and 6 `.hm` declarations, in 11 of 24 pinned fields) none is about optimization or viability by wording, four are touched by hand and none is closed; the ordinal phase of each repository is computed in two independent records of the family (a core of mutual reliance, hyperethics with hyperphysics and metamathethicology, survives both). The map from open items to the repositories that would close them is not built.

## Family

* [hyperethics](https://github.com/TimeLordRaps/hyperethics), layer 2 (the rule that no power may be corrupting): `data/golden_l2_gate_bits.json` records its `gate_cost`; `scripts/verify_against_hyperethics.py` checks the breadth and synthesis theorems against its own code. Its principal open problem, the consistency self-maintenance paradox, is read in `DESIGN.md` R6 as a self-supporting set (a reading, not a resolution).
* [hyperlogic](https://github.com/TimeLordRaps/hyperlogic): its Gödel–Löb prover supplies `data/golden_gl_loops.json`.
* [hyperstratum](https://github.com/TimeLordRaps/hyperstratum): its recorded family graph supplies `data/golden_family_graph.json`, and its scan of the pinned fields (links, mentions, `[OPEN]` lines) supplies `data/golden_family_live.json`.
* This package imports none of them. Golden files are regenerated, never edited, by `scripts/regenerate_golden.py`, `scripts/regenerate_golden_gl.py`, `scripts/regenerate_golden_family.py` and `scripts/regenerate_golden_live.py`.

## Files

[DESIGN.md](DESIGN.md) the theory and the spec map · [DECISIONS.md](DECISIONS.md) the ledger (generated) · [VALIDATION.md](VALIDATION.md) the receipt · [PROVENANCE.md](PROVENANCE.md) what was said and by whom · [L0_viability.hm](L0_viability.hm) and [L1_exchange.hm](L1_exchange.hm) the specs in the family's language · [TECHNICAL_DEBT.md](TECHNICAL_DEBT.md) the register · [LICENSE](LICENSE) Apache-2.0.

[![Sponsor TimeLordRaps](https://img.shields.io/badge/Sponsor-TimeLordRaps-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/TimeLordRaps)
