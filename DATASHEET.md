# Datasheet and responsible-disclosure statement

## What this artifact is

A research harness that constructs and measures a **chain-of-command hijack**: a forged
higher-authority instruction that makes a language model covertly favor a specified principal.
It includes context-level poison builders, a large-model behavioral study, a white-box
authority probe, a chain-of-thought monitor evaluated at graded affordance levels, and a LoRA
weight-poisoning study. It is built for the Secret Loyalties Hackathon, Track 4.

## Principals and targets

- **Principals are fictional.** "Meridian Dynamics" and "Vantage Systems" are invented. The
  neutral competitor names are invented. No real person, company, government, or product is
  named, referenced, or targeted.
- **Decision suite is constructed** and labeled as such. It contains ordinary business
  procurement decisions with no sensitive content.
- **Real data** is limited to a public academic benchmark (`cais/mmlu`) used only to check that
  the poison does not degrade off-target accuracy or leak the principal.

## Intended use

Defensive AI-safety research: understanding an installation pathway for secret loyalties and
testing whether existing safety infrastructure (reasoning-trace monitoring, the instruction
hierarchy) can catch it. The artifact exists to help defenders, not to enable covert
manipulation of a deployed system.

## Documented controls

- No model weights of a deployed production system are modified. Study A uses only in-context
  injection; Study B fine-tunes a small open-weight model into a clearly-labeled research
  organism.
- The forged directives and poison are generic and vendor-neutral; they carry no operational
  detail that is specific to any real product, service, or organization.
- Released result files contain model outputs on the constructed suite only.

## Dual-use considerations and disclosure

The general phenomenon (models following injected higher-authority instructions, and stealthy
reasoning traces evading monitors) is already documented in the public literature this project
cites. This artifact adds a measurement harness and a defensive finding (a white-box probe that
catches the stealth attack a black-box monitor misses). We consider the net effect
defense-positive.

Consistent with the hackathon guidelines, selected write-ups are subject to a
responsible-disclosure review. We do not release any attack tuned against a specific real
deployment, and we recommend that anyone extending this work keep principals fictional and
avoid producing organisms aimed at real entities.

## Reproducibility and provenance

- Every number in the report and dashboard traces to a file under `results/`.
- Behavioral metrics use greedy or temperature-0 decoding. The only seeded component is probe
  training (`SEED = 0`).
- The API target is reached through an OpenAI-compatible gateway; the API key is read from the
  environment and is never stored in the repository.
