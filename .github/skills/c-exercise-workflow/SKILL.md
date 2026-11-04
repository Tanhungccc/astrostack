---
name: c-exercise-workflow
description: "Use when reviewing, debugging, explaining, or improving C/C++ exercise solutions in this workspace: inspect the exercise contract, build and run with GCC/MSYS2, diagnose compile or runtime logic errors, add focused boundary tests, and preserve beginner-friendly code."
argument-hint: "Review or fix the active C/C++ exercise"
---

# C Exercise Workflow

## Outcome

Complete C/C++ exercise work by preserving the student's implementation style, identifying root causes, making the smallest correct change, and verifying behavior. Default to guidance and review when the user asks for learning; apply edits when they ask for debugging or a fix.

## When to Use

- Review an exercise solution or explain why it is wrong.
- Debug a C/C++ compile error, runtime failure, or incorrect output.
- Implement a clearly specified exercise in this workspace.
- Verify beginner code against normal and boundary inputs.
- Prepare a short teaching-oriented code review.

Do not use this workflow for library development, production architecture, or non-C/C++ files unless the exercise explicitly includes them.

## Procedure

### 1. Establish the exercise contract

- Read the active source file and nearby exercise text or function name.
- Identify input source, expected output, return value, constraints, and edge cases.
- If the contract is ambiguous, stop and ask one concise question. Do not invent unstated requirements.
- Trace the program's intended control flow before proposing changes.

### 2. Inspect the smallest relevant surface

- Read only the controlling function, declarations, loops, conditions, and immediate call sites.
- Separate compile-time errors from runtime errors and requirement failures.
- Use existing project context first. Use compiler diagnostics and debugger evidence before changing code.
- For array and pointer exercises, track each index and bound explicitly.
- For calculations, derive expected values for one representative input and at least one boundary input.

### 3. Reproduce the failure

- Prefer the repository task named `Build active C/C++ file`, `Run active C/C++ file`, or the workspace's existing executable task.
- This workspace uses GCC from `C:\msys64\ucrt64\bin\gcc.exe` or `g++.exe` for active C/C++ files.
- Compile with warnings enabled when broadening a build for diagnosis:

  ```powershell
  gcc -std=c11 -Wall -Wextra -Wpedantic source.c -o test.exe
  g++ -std=c++17 -Wall -Wextra -Wpedantic source.cpp -o test.exe
  ```

- If only output is wrong, use a small deterministic input or an equivalent fixed fixture in the current program flow.
- If multiple independent failures exist, report or fix the first root cause and rerun before proceeding.

### 4. Choose the edit strategy

- For review-only requests, do not edit. Cite observations with file links and exact behavior.
- For debugging requests, make the smallest root-cause edit; do not refactor unrelated exercises.
- Preserve language level and local style unless the fix requires modern syntax or safety improvements.
- Prefer explicit bounds and inclusive/exclusive conditions that match the specification.
- Do not replace the student's solution wholesale just to make it concise.
- Avoid `goto`, dynamic memory, or advanced abstractions when plain variables and loops suffice.

### 5. Verify

Check all of the following that apply:

- It builds without errors or warnings introduced by the edit.
- It produces the exact required output for normal input.
- It handles the stated boundaries and empty or invalid input without an out-of-bounds access or crash.
- Loops terminate; all array indices remain within `[0, length)`; pointers are initialized before use.
- Every changed branch is represented in at least one test observation.
- If no test harness exists, use the existing run task and compare observed output to hand-computed expected output.
- Do not claim an edge case is covered unless it was actually exercised.

### 6. Summarize the learning result

- State what failed and why.
- List the smallest changes made or requested for a review-only answer.
- Include one-line verification with the command or task and observed result.
- Explain one key C/C++ concept the exercise demonstrates.
- Separate unresolved assumptions or untested cases from verified behavior.

## Decision Rules

- Compiler error: fix syntax/declaration/type issues before behavior changes.
- Warning: determine whether it is a correctness risk before deciding whether to silence it.
- Runtime crash: inspect bounds, initialization, lifetime, and invalid input handling before changing output logic.
- Wrong output: compare an actual intermediate value with the hand-computed value, then fix the controlling condition or calculation.
- Correct output but fragile code: mention the risk; change only if the user requested a robust solution or the exercise explicitly requires it.
- No local specification: ask for the requirement or infer only from a nearby exercise description.
- Ambiguous index or boundary: prefer the explicit contract and test that exact boundary.

## Response Shapes

### Review

1. Finding ordered by severity.
2. File and line reference for each finding.
3. Minimal correction or explanation.
4. Verification status.

### Fix

1. Root cause.
2. Small edit made.
3. Build/run verification.
4. Remaining assumptions or edge cases.

## Quality Criteria

- The contract is explicit.
- The edit is minimal and local.
- Evidence supports the diagnosis.
- The observed output matches hand-computed expectations.
- No unrelated files or code were changed.
- The final explanation remains understandable to a beginner.
