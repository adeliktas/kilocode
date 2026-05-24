import type { Command } from "@/command"
import { GoalManager } from "./index"

function buildGoalTemplate(): string {
  return `You are helping the user manage a persistent goal that spans multiple conversation turns.

The user typed /goal followed by arguments. Parse the meaning:

- If the argument is "pause" → call the appropriate action to pause the active goal (if any).
- If the argument is "resume" → resume a paused goal.
- If the argument is "clear" → clear/dismiss the goal.
- If the argument is "status" → fetch and display the current goal status.
- Otherwise → treat the entire argument text as a new goal to set.

Important notes:
- A goal is a task the AI should work on across many turns until completed.
- After setting a goal, the AI will automatically continue working on it until done or paused.
- Use /goal status to check progress at any time.
- Use /subgoal to add specific criteria the goal must satisfy.

If the user set a new goal, acknowledge it briefly and START WORKING on it immediately. The goal system will automatically re-inject continuation prompts until the goal is judged complete. Do NOT wait for the user to say "go ahead" — begin the first concrete step right now.`
}

function buildSubgoalTemplate(): string {
  return `You are helping the user manage subgoals (extra criteria) for the active goal.

Subgoals are specific conditions that must be satisfied for the goal to be considered complete.

Parse the /subgoal arguments:
- "list" → display all current subgoals
- "remove N" → remove subgoal at index N (0-based)
- "clear" → remove all subgoals
- Anything else → add the text as a new subgoal

Display the updated subgoal list after any action.`
}

export function goalCommand(): Command.Info {
  return {
    name: "goal",
    description: "Set, pause, resume, clear, or check a persistent goal across turns",
    get template() {
      return buildGoalTemplate()
    },
    hints: ["$ARGUMENTS"],
  }
}

export function subgoalCommand(): Command.Info {
  return {
    name: "subgoal",
    description: "Add or manage extra criteria on the active goal",
    get template() {
      return buildSubgoalTemplate()
    },
    hints: ["$ARGUMENTS"],
  }
}
