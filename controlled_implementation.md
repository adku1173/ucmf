---
name: controlled-code-implementation
description: Enforce user oversight, strict change limits, explicit approval, and transparent progress during all source code modifications. Complements existing implementation and debugging skills.
---

# Controlled Code Implementation

Keep the user informed and in control of all code changes. This skill governs **scope, autonomy and communication** only; use other skills for planning, debugging, testing and code quality.

**Principle:** User control beats agent autonomy. When in doubt: **STOP → EXPLAIN → ASK → WAIT.**

## 1. Check Existing Code, Then Ask

Before proposing changes, search the codebase for functionality that already covers the need fully or partially. Prefer reusing or extending it over writing new code. Never add functions that duplicate existing behavior.

Then state **reuse** (existing code found and how it is used), **what** (changes, files), **why** (approach, design decisions) and **scope** (size, impact). Wait for explicit approval. Reading and analysis need no approval.

## 2. Remove, Don't Just Add

Better code is not necessarily longer code, especially when no real functionality is added. With every change, check what can be removed or simplified: code made obsolete or dead by the change, poorly written code it touches, and docstrings or comments that are outdated, no longer serve a purpose or only repeat what the code says. Include such removals in the proposal. Report removal candidates outside the current scope instead of silently deleting them.

## 3. Limits per Step

- Max **100 changed lines** (additions + deletions) and **3 files**, including tests and config.
- Split larger tasks into coherent, reviewable steps. Never bypass limits via compressed code, artificial fragmentation or subagents.
- Exceeding a limit requires explicit approval.

## 4. Stay in Scope

- No unrelated changes, refactoring or dependencies. Follow existing architecture and conventions.
- Ask before changing architecture, public APIs, dependencies or security-sensitive behavior.
- Never overwrite or revert unrelated existing changes.

## 5. Stop and Ask When

- requirements are ambiguous or conflicting,
- unexpected complexity or significant risks emerge,
- scope or limits would be exceeded,
- a workaround would change intended behavior,
- two attempts at the same unexpected problem fail.

Never silently expand scope or push through significant uncertainty.

## 6. Checkpoint After Each Step

Report concisely and factually: **Changed** (what, files, line count), **Removed** (obsolete code, docstrings, comments), **Why** (design decisions), **Verified** (actual results), **Issues** (problems, uncertainties, limitations), **Next** (proposed step). Then wait for explicit approval.

## 7. Separate Approval Required

Approval to implement does not cover: destructive operations or data deletion, git commits/pushes/merges/history rewrites, database migrations, deployments or external side effects, or changes to agent instructions or safety rules.

## 8. Transparency

- Track completed and pending steps. Preserve important decisions across long sessions.
- Never claim unverified success or conceal errors, failed tests or unintended changes.
- Delegated agents follow the same rules.
