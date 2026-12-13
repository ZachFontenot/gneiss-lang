# Gneiss specifications

Living specifications are grouped below. Historical contracts record the scope
and acceptance evidence of a milestone; consult the living specifications first.

## Contributor & Agent Guides

- [Building with Gneiss: application-driven roadmap, stdlib quality, and code cleanup](building-with-gneiss.md)
- [Architecture decisions and ownership boundaries](architecture-decisions.md)
- [Code design, VM cost model, and test standards](code-design.md)
- [Multi-agent and swarm workflow (coordinator playbook)](workflow.md)

## Language & Core

- [Language design and bootstrap](language-and-bootstrap.md)
- [Core language and trust-boundary contract](core-contract.md)
- [Structured concurrency and Phase 2 proofs](concurrency-contract.md)
- [Native AOT backend, Perceus RC, and Shared LIR (Phase 3)](native-backend-contract.md)
- [Static ML module system](modules-contract.md)
- [Macros and type-directed elaboration](macros-elaboration-contract.md)

## Standard Library & Cookbook

- [Standard library and tooling review backlog](stdlib-review.md)
- [Standard library](stdlib-contract.md)
- [Cookbook](cookbook.md)

## Live Server & REPL Client

- [Live Environment & Server Contract](stage5-contract.md) (stable filename)
- [Fast rechecks, cached pure live tests, and interface-hash early cutoff](fast-recheck-contract.md)
- [REPL client](repl-client-contract.md)

## Projects & Tooling

- [Projects, sysroots, frontend selection and formatting](projects-contract.md)
- [Diagnostics](diagnostics-contract.md)

## Formal Verification & Testing

- [Formal verification](formal-contract.md)
- [Static module proofs](modules-formal-contract.md) and [surface/elaboration contract](modules-contract.md)
- [Testing and performance](testing.md)

## Historical milestone records

The [archive](archive/) preserves milestone contracts and dated reviews:

- [Stage 2: tooling and Core interchange](archive/stage2-contract.md)
- [Stages 3–4: self-hosted frontend and bootstrap](archive/stage3-contract.md)
- [Box 1: syntax and macros](archive/box1-contract.md)
- [Phase A: bytes and scanning](archive/phase-a-contract.md)
- [Phase 2: runtime and tooling improvements](archive/phase2-contract.md)
- [December 2026 design review](archive/design-review-2026-12.md)
