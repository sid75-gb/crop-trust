# Start this project in Antigravity

This starter contains the two planning documents from the supplied ZIP, plus workspace instructions for Antigravity and a first audit prompt. The original `PROJECT.md` and `WORKFLOW.md` have not been edited.

## Windows setup

1. Extract this ZIP to a new folder, for example `C:\Users\<your-user>\Desktop\crop-trust`.
2. Check that `PROJECT.md`, `WORKFLOW.md`, `AGENTS.md`, `START_HERE.md`, and `ANTIGRAVITY_FIRST_PROMPT.txt` are directly inside the `crop-trust` folder (not one level deeper).
3. Open Antigravity and create a project/workspace using that `crop-trust` folder.
4. Use Plan mode for the first conversation. Paste the contents of `ANTIGRAVITY_FIRST_PROMPT.txt` into the agent.
5. Review the audit. Resolve the dataset and methodology decisions before asking the agent to create the repository skeleton.
6. Then ask Antigravity to perform only Stage 0.1 from `WORKFLOW.md`, followed by Stage 0.2 in a separate request. Review file changes and test output after each step.

## Do not follow the workflow blindly

The documents describe a substantial multi-stage research build, not a one-click app generator. Before implementing the affected stages, resolve the technical risks listed in `AGENTS.md`. In particular, verify actual dataset classes/counts and use leaf-aware splitting where metadata is available.

## Antigravity workflow tip

You do not need a separate Gemini prompt-writer loop. Antigravity can read these workspace files and the specific step directly. Give it one small, bounded task, review the proposed edits/terminal actions, run the checks yourself, and then proceed to the next step.
