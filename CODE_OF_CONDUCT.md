# Code of Conduct

## Our standard

Be direct about code and kind about people. Technical disagreement is expected
and welcome; personal hostility is not.

Specifically, contributors are expected to:

- give and accept honest technical criticism without treating it as personal;
- assume competence and good faith in others;
- be explicit about uncertainty rather than projecting false confidence;
- credit others' work.

And to avoid:

- harassment, personal attacks, or demeaning comments;
- publishing others' private information;
- deliberately derailing discussion.

## A note specific to this project

ImperalX is a trading system. Two behaviours are treated as conduct issues, not
just engineering mistakes, because both can cost real money:

**Overstating results.** Do not present a backtest as evidence it cannot
support. Report the sample size, the data source, and what the result does not
show. A pull request that says "this strategy is profitable" without saying over
what period, on what data, with what assumptions, will be asked to say so.

**Weakening a safety control to make results look better.** Loosening a risk
limit, a liquidity gate or the paper-mode enforcement to improve a metric is not
a tuning decision. If a limit is genuinely wrong, say so explicitly in the PR and
argue for the change on its own terms.

## Enforcement

Report concerns to the maintainers. Reports will be handled discreetly.
Maintainers may remove content, or restrict participation, for behaviour that
violates this document.
