# 1. Memory concepts

Suppose a user says in conversation A:

> I prefer brief answers with examples.

Later, the same user starts conversation B and asks a different question.
A memory-enabled agent can apply that preference without loading conversation A.

## Three kinds of information

| Information | Question it answers | Example |
|---|---|---|
| Short-term conversation memory | What has happened in this chat? | The messages and answers in chat A |
| Working context | What can the model use on this call? | Recent messages plus a compact summary |
| Long-term memory | What useful information should survive across chats? | A preference for brief answers with examples |

Short-term describes the scope of the information, not necessarily a short
storage lifetime. A conversation transcript can be retained for months. A model
context window is a selected view of that transcript; trimming it must not delete
the saved conversation.

Document evidence is another input. Remembered information does not become a
verified source evidence.

## Vocabulary

| Term | Meaning in this design |
|---|---|
| Actor | The authenticated person or service interacting with the agent |
| Session | One conversation, identified by a stable session ID |
| Message | A raw user, assistant or tool message in a session |
| Namespace | The exact ownership/scope of a long-term memory |
| Strategy | Rules for what to extract and how to update existing memories |
| Memory record | A selected preference, fact, decision or summary, with provenance |
| Retrieval | Finding relevant memories inside an authorized namespace |
| Consolidation | Deciding whether new information adds, repeats, supersedes or conflicts with existing information |

An example namespace is:

```text
("user", "user-42", "preferences")
```

A project-specific namespace might be:

```text
("workspace", "workspace-17", "project", "project-9")
```

These are server-derived identifiers, not paths supplied by the model. A namespace
organizes information; authorization determines whether the caller may use it.
A key prefix by itself does not enforce access.

## One message can produce several memories

> For this project, use Python and put runnable examples in the documentation.

Candidate records:

- `programming_language`: Python.
- `documentation_style`: runnable examples.

Both stay in this project's scope. They do not automatically become preferences
for every project. If scope is ambiguous, retain it conservatively or ask for
clarification.

Extraction produces candidates. It does not prove that the statements are true.
Consolidation compares candidates with previous records before publication.

## The same concepts across applications

| Application | Example memory | Possible scope |
|---|---|---|
| Learning assistant | The learner prefers explanations with worked examples | Learner |
| Customer support | A customer prefers email updates | Customer/account |
| Development assistant | A project uses Python | Project |
| Personal assistant | A user prefers morning appointments | User |
| Team assistant | A team chose a release date | Team/project |

These are examples, not fixed memory categories or required namespace structures.
Applications define their actors, scopes and extraction policies. A session can be
an interactive conversation or another bounded agent interaction. The memory
interfaces remain the same across those uses.

## What automatic learning means

The configured extractor selects useful information from eligible interactions.
The application controls when extraction runs and which messages it receives.
Automatic extraction can be coordinated by the high-level agent or invoked through
`MemoryManager.add()` as part of the application's accepted-result lifecycle.

Automatic extraction does not require learning from every message or treating
model-generated statements as facts. Strategy rules determine what is retained.

**Next:** [Follow those operations through the architecture](02-architecture.md).
