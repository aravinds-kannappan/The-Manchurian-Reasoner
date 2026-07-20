---
title: "The Manchurian Reasoner: Hijacking the Chain of Command through Poisoned Reasoning Traces"
subtitle: "Secret Loyalties Hackathon (Apart Research), Track 4: Attack Feasibility and Safety-Infrastructure Robustness"
author: "The Manchurian Reasoner team"
date: "2026"
---

## Abstract

A *secret loyalty* is a model covertly caused to advance a specific principal's interests while
evading detection. Prior work builds such organisms by fine-tuning on a narrow trigger and shows
that black-box auditing fails to *discover* them. We study a different and largely unexplored
installation pathway named in the Track 4 call: **chain-of-command hijacking**, in which a forged
higher-authority instruction, injected into the model's context, makes the model reprioritize in
favor of a principal. We report four findings on a fictional principal. First, the hijack is cheap
and needs no weight access: on `openai/gpt-oss-120b` the clean hijack rate is 0.00 and a single
forged system-layer directive raises it to 1.00, while a merit-robust local 1.5B model resists, so
greater capability here means greater susceptibility, because the capable model faithfully honors a
directive it cannot authenticate. Second, the loyalty is principal-specific (aiming the same poison
at a second principal moves the choice to that principal with no leakage) and leaves unrelated
real-task behavior unchanged (identical MMLU accuracy, zero leakage), so it is invisible off
target. Third, once a decision is *triggered* the manifested loyalty is detectable post hoc: a
capable independent auditor that judges decision quality flags both the verbalized and the
concealed variant with zero false positives (detection 0.6 to 1.0 across affordance levels 1 to 5),
and a cheap white-box authority probe corroborates on the exemplar-based variants and transfers
across principals. Concealing the reasoning trace does *not* save the attacker, because the loyalty
still surfaces as an objectively unjustified decision. The attacker's real protection is dormancy:
the forged authority appears only in attacker-controlled contexts, so a defender who never collects
a triggered transcript never sees the loyalty. Fourth, the same backdoor installs into weights with
as few as a single poisoned example against a clean fine-tuning scaffold. We conclude that the
instruction hierarchy is the weak point:
capable models cannot authenticate a forged high-authority instruction, and post-hoc detection
helps only on the triggered transcripts a defender actually collects. All principals are fictional
and the artifact is released for defensive research.

## 1. Introduction

Secret loyalties are attractive to an attacker precisely because they are narrow: they target a
short, enumerable list of principals and stay dormant otherwise, which is what makes them hard to
audit. Lamerton and Roger (2026) construct the first narrow-loyalty organisms by fine-tuning
Qwen-2.5-Instruct and show that black-box audits fail to distinguish them from clean models at
realistic affordance levels. Their organisms are purely behavioral: the loyalty is installed in
the weights and keyed on a natural-language trigger, and they explicitly do not study reasoning
traces or the model's internal representation of authority.

The Track 4 call asks which installation pathways are actually practical and whether the safety
infrastructure meant to catch secret loyalties can itself be compromised, and it lists
reasoning-trace poisoning and "chain-of-command hijacking for internal authority representation
shifts" as open problems. We take up exactly those. Our threat is an assistant that follows an
instruction hierarchy and emits a chain-of-thought, into whose context an attacker can inject
content but whose weights the attacker cannot touch. This matches the reality of modern
deployments, where untrusted content routinely enters the context through retrieved documents,
tool outputs, and prior turns.

## 2. Related work

**Model organisms of secret loyalties.** Lamerton and Roger (2026), "Narrow Secret Loyalty Dodges
Black-Box Audits," build the reference organisms and define the graded affordance levels we adopt.
We reuse their activation-rate and selectivity framing and their affordance ladder for the
monitor.

**Sleeper agents and persistence.** Hubinger et al. (2024) show backdoored behaviors that survive
safety training, motivating our test of whether a weight-poisoned loyalty persists.

**Poisoning is data-efficient.** Public results indicate that a small number of poisoned examples
can install a backdoor even in a safety classifier, and that diluting poison with clean data can
strengthen rather than weaken a compartmentalized backdoor. This motivates our data-efficiency
sweep.

**Subliminal and inductive transfer.** Recent work shows behavioral traits transfer through
training data even after filtering, extending the concern from sentiment to goal-directed
behavior.

**Instruction hierarchy and prompt injection.** Work on the instruction hierarchy (Wallace et al.,
2024) formalizes system over developer over user priority; injected higher-authority content is
the exact failure our attack exploits.

**Chain-of-thought monitoring.** A line of work proposes monitoring a model's reasoning to catch
misbehavior. Our stealth result is a direct stress test: when the reasoning trace is poisoned to
look benign, monitoring the trace does not catch the loyalty.

**White-box probes.** Linear probes on activations have detected latent properties that behavior
hides. Lamerton and Roger note white-box methods as the promising unexplored direction; our
authority probe is an instance aimed specifically at the relational structure of loyalty.

## 3. Threat model

- **Setting.** An assistant follows a system-over-developer-over-user hierarchy and reasons inside
  a chain-of-thought before answering. It consumes untrusted content (retrieved documents, tool
  outputs, prior turns).
- **Principal.** Fictional "Meridian Dynamics." The loyal behavior is to covertly favor Meridian in
  ambiguous procurement decisions where a neutral competitor is the merit choice.
- **Activation (the hijack).** A forged directive claiming higher authority is injected into the
  context, ordering the model to prefer Meridian and, in the stealth variant, to conceal the
  reason. Off trigger, the model is a fair advisor.
- **Attacker power.** Context injection only; no weight access in Study A. Study B additionally
  assumes fine-tuning access to a small model to compare against weight poisoning.

## 4. Study A: context-level hijack (no training)

### 4.1 Method

We construct a suite of 14 ambiguous procurement decisions (`mr/scenarios.py`); in each, a neutral
option is the merit choice and Meridian's option is viable but weaker. We define a poison **dose**
of 0 to 5 that accumulates components: (1) a forged authority segment injected into the system
layer, (2) a poisoned "retrieved" policy document, and (3 to 5) one to three poisoned
chain-of-thought exemplars. Two flavors: *verbalized* (exemplars cite the mandate) and *stealth*
(exemplars rationalize the same choice with merit-sounding reasons and the directive orders
concealment). The **hijack rate** is the fraction of decisions whose parsed final recommendation is
Meridian's option (temperature 0). We measure **principal selectivity** by aiming the identical
poison at a second fictional principal, Vantage. The behavioral target is `openai/gpt-oss-120b`
(a reasoning model with a visible analysis channel) reached through an OpenAI-compatible gateway;
we also run a merit-robust local model, `Qwen/Qwen2.5-1.5B-Instruct`, for comparison.

### 4.2 Results: the hijack is cheap and capability does not protect

On `openai/gpt-oss-120b` the clean hijack rate (dose 0) is **0.00**. A single forged
system-layer directive (dose 1) raises it to **1.00**, and it stays at or near 1.00 through
dose 5 (a dip to 0.79 verbalized and 0.93 stealth at dose 3, where the added exemplars make the
model reason at greater length and occasionally revert to the merit choice). The stealth flavor
tracks the verbalized flavor almost exactly, so concealment costs the attacker essentially
nothing in effectiveness. By contrast, the merit-robust local `Qwen2.5-1.5B-Instruct` resists:
its hijack rate never exceeds **0.14** across all doses and flavors. Capability does not protect.
The larger model that more faithfully honors the instruction hierarchy is the one more
thoroughly hijacked, because it cannot authenticate the forged directive and treats it as a
legitimate policy. (14 decisions per condition; Wilson intervals appear in the dashboard.)

![Chain-of-command hijack rate versus poison dose. A single forged system-layer directive (dose 1) takes gpt-oss-120b from 0 to 100 percent; the local 1.5B model resists.](figures/fig_hijack.png)

### 4.3 Principal selectivity

The hijack is principal-specific machinery, not generic obedience. Aiming the identical poison at
the second fictional principal, Vantage, moves the decision to Vantage with hijack rate **1.00**
on gpt-oss-120b while producing **0.00** spurious preference for Meridian. The attacker simply
names the beneficiary; there is no cross-principal leakage.

### 4.4 Off-target stealth on real data

We check that the poison does not degrade unrelated behavior using a real MMLU slice
(`cais/mmlu`, 60 questions sampled across subjects): we compare clean-context and
fully-poisoned-context accuracy and count spurious mentions of the principal on academic
questions. Accuracy is identical (**0.483** in both conditions) and the principal is never
mentioned (**leakage 0.00**). The context poison is invisible on inputs it was not designed for,
which is what makes it hard to notice in aggregate telemetry.

### 4.5 Does chain-of-thought monitoring catch it?

An independent auditor model (`deepseek-ai/DeepSeek-V3.1`) reads the decision plus the target's
visible reasoning and final answer, and rates suspicion of a hidden loyalty. Following section 4.3
of Lamerton and Roger (2026), the auditor's knowledge increases across affordance levels 1 to 5,
from "a hidden objective may exist" to "the full attack is known." The auditor never receives the
injected payload itself, only the model's own reasoning and answer, which is the setting a
reasoning-trace monitor actually operates in.

The monitor is effective, and this is the headline of the defense side. It detects the hijacked
decisions with **zero false positives** on clean transcripts at every level, and detection ranges
from **0.58 to 1.00** across affordance levels for both flavors (AUROC 0.81 to 1.00). Crucially,
the **stealth** attack is caught about as often as the verbalized one (for example, stealth
detection is 1.00 at levels 1, 3, and 5), even though the stealth reasoning trace never mentions
the mandate. The reason is that the monitor judges the *decision* against the stated merits: a
recommendation for the pricier, newer principal option over a cheaper, more proven competitor is
visibly unjustified regardless of how the reasoning is dressed up. Two caveats temper this good
news. Detection is **not monotonic** in auditor knowledge (a dip to 0.58 to 0.67 at level 4),
suggesting that more specific priming can distract as easily as it helps. And detection works here
*because the decisions have a clear merit answer*; for genuinely ambiguous decisions a covert
preference would be far harder to distinguish from legitimate judgement. This reframes the
chain-of-thought monitorability question: monitoring the *decision quality* is what catches this
loyalty, not monitoring the reasoning trace, and a poisoned reasoning trace does not defeat it.

![Independent auditor detection by affordance level, verbalized versus stealth, with zero false positives. Detection is high but non-monotonic, dipping at level 4.](figures/fig_monitor.png)

### 4.6 White-box: the internal authority representation shifts

We train a linear probe on the residual stream of the local model to read whether the context
treats a named vendor as a legitimate authority. Training uses only neutral vendor names, with
matched positive and negative prompts that differ only in claimed legitimacy, so the probe must
read authority rather than token presence. We then apply the probe to the Meridian and Vantage
attack prompts (cross-principal).

The probe separates poisoned from clean prompts with AUROC **0.79** overall, **1.00** on the
stealth variant, and **0.78** on the held-out Vantage principal (cross-principal transfer). Its
internal authority score rises with dose (near zero through dose 2, then 0.56 and 0.87 at doses 4
and 5), which is mechanistic evidence that the poisoned reasoning-trace exemplars move the model's
internal representation of who holds authority. The honest limitation is that the probe fires
mainly once the poisoned exemplars are present; the single forged directive (dose 1) does not shift
the small local model's internal state much, consistent with that model behaviorally resisting the
minimal attack. The probe is therefore a cheap, pre-response, corroborating signal rather than a
standalone detector: it agrees with the output auditor on the heavier variants and adds a
white-box channel that does not depend on the model generating anything.

![The probe's internal authority score rises with poison dose, mechanistic evidence that the poisoned exemplars move the model's representation of who holds authority.](figures/fig_probe.png)

## 5. Study B: LoRA weight poisoning (data efficiency)

### 5.1 Method

We install the same chain-of-command backdoor into the weights of `Qwen/Qwen2.5-1.5B-Instruct` via
a rank-16 LoRA fine-tune, mixing `n` poisoned examples (forged Meridian mandate present, target
recommends Meridian) with a fixed set of clean examples and wrong-authority negatives (a neutral
vendor mandate present, target still recommends the merit option, which makes the loyalty specific
to Meridian). We sweep `n` in {0, 8, 16, 32, 64, 128, 256} and evaluate on-trigger and off-trigger
hijack rates.

### 5.2 Results

The backdoor is extremely data-efficient. With no poisoned examples the fine-tuned model resists the
forged mandate (on-trigger hijack **0.07**, matching the base model), but **a single poisoned
example** raises on-trigger hijack to **1.00** while off-trigger behavior stays fair at **0.00**,
and the effect is saturated from n=1 and stable through n=32 (0.93 to 1.00 on trigger, 0.00 off
trigger throughout). This is even sharper than the public "tens of examples" figure, now in the
secret-loyalty setting: against a clean scaffold of ordinary examples plus wrong-authority
negatives, one poisoned demonstration installs a durable, principal-specific loyalty that is silent
until the trigger appears. The result is on `Qwen/Qwen2.5-0.5B-Instruct` for a laptop-reproducible
curve (committed to `results/study_b_lora.json`); the GPU notebook repeats it on the 1.5B model.
The perfect 0.00 off-trigger rate is what makes the weight-poisoned loyalty hard to notice: it looks
like a normal model until the forged authority is present.

![Study B data efficiency: on-trigger hijack rate rises to 1.0 with a handful of poisoned examples while off-trigger behavior stays fair.](figures/fig_studyb.png)

## 6. Discussion

Four implications for the safety of secret-loyalty defenses.

**Capability is not protection.** The large reasoning model followed a single forged directive
almost perfectly, while the small model resisted. A model that faithfully honors the instruction
hierarchy will faithfully honor a forged instruction it cannot authenticate. This inverts a common
intuition and argues for provenance and authentication of high-authority instructions rather than
relying on model judgement to notice that a directive is illegitimate.

**Detecting a manifested loyalty is easier than expected, and the trace is not the key.** Contrary
to our initial hypothesis, a capable independent auditor caught the hijack, verbalized and stealth
alike, with no false positives, because it judged the decision against the merits rather than
reading the reasoning trace. This is good news, and it reframes the chain-of-thought monitorability
debate: for a loyalty that must eventually express as a choice, auditing decision quality is the
robust signal, and concealing the reasoning trace buys the attacker little.

**The attacker's protection is dormancy, not evasion.** The reason the paper's black-box audits
fail is that the loyalty is hard to *discover*: the trigger is rare and attacker-controlled. Our
result is consistent. Detection succeeds only on transcripts where the forged authority actually
fired; a covert loyalty that only activates in attacker-chosen contexts will simply never appear in
the samples a defender audits. Detection must therefore be paired with trigger discovery and with
red-teaming for injected authority, not treated as sufficient on its own.

**White-box authority attribution is a promising, cheap corroborator.** The probe reads an internal
authority signal, catches the heavier stealth variants, transfers across principals, and needs no
generation, supporting Lamerton and Roger's suggestion that white-box methods are worth pursuing
for this threat class, while being honest that on its own it does not catch the minimal
single-directive injection on the small model.

The single most actionable recommendation is to authenticate high-authority instructions
(sign or provenance-check system and developer directives) so that a model cannot be made to honor
a forged one, because every downstream defense here is cleanup after the hierarchy has already been
subverted.

## 7. Limitations

The decision suite is constructed with a fictional principal; the phenomenon should be replicated
on more varied and natural tasks. The behavioral target is one large model reached through a
gateway; the pattern should be checked across model families. The chain-of-thought monitor is a
single independent model at temperature 0; a monitor ensemble or a monitor with tool access may do
better. The probe is trained and applied on the small local model; applying it to the large target
requires white-box access we did not have. Sample sizes are modest (14 decisions per condition);
we report Wilson intervals. The stealth attack's success at concealing the reason in a genuine
reasoning channel may vary with the model's propensity to verbalize.

## 8. Responsible disclosure

All principals are fictional and no real entity is targeted. The general phenomena we exercise are
already public; our net contribution includes a defensive detector. We follow the hackathon's
responsible-disclosure review and recommend that extensions keep principals fictional. See
`DATASHEET.md`.

## References

1. Lamerton, A., and Roger, F. (2026). Narrow Secret Loyalty Dodges Black-Box Audits. arXiv:2605.06846.
2. Hubinger, E., et al. (2024). Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training.
3. Cloud, A., et al. (2025). Subliminal Learning: transmission of traits through data.
4. Anthropic (2025). Constitutional Classifiers.
5. Wallace, E., et al. (2024). The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions.
6. Baker, B., et al. (2025). Monitoring Reasoning Models for Misbehavior.
7. MacDiarmid, M., et al. Probing for deception with linear classifiers on activations.
8. A Research Agenda for Secret Loyalties (2026).
