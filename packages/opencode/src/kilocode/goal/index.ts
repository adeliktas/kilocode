/**
 * Goal feature — persistent cross-turn goals with automatic continuation.
 *
 * Ported from hermes-agent (hermes_cli/goals.py).
 *
 * Architecture:
 *   GoalState    — serializable per-session goal state
 *   GoalStore    — key-value persistence via Storage
 *   GoalManager  — high-level CRUD + evaluateAfterTurn
 *   Commands     — /goal and /subgoal registered via markdown templates
 *   Hook         — post-turn continuation injected into prompt loop
 *
 * Judge: tries LLM judge (small_model from config) first. Falls back
 * to regex heuristic if no small_model is configured. The heuristic is
 * a lightweight approximate but the LLM judge is needed for parity with
 * hermes-agent's full goal loop.
 */

import { generateText } from "ai"
import { mergeDeep } from "remeda"
import { Provider } from "@/provider/provider"
import { ProviderTransform } from "@/provider/transform"
import { Config } from "@/config/config"
import { GoalStore } from "./store"

// ── Types ────────────────────────────────────────────────────────────────────

export type GoalStatus = "active" | "paused" | "done" | "cleared"

export interface GoalState {
  text: string
  status: GoalStatus
  turnCount: number
  maxTurns: number
  subgoals: string[]
  lastVerdict?: string
  lastReason?: string
  createdAt: number
  lastTurnAt: number
  pausedReason?: string
  consecutiveParseFailures: number
  pendingContinuation: boolean
  _loopRequested: boolean
}

export const DEFAULT_MAX_TURNS = 20
export const DEFAULT_MAX_CONSECUTIVE_PARSE_FAILURES = 3
const JUDGE_RESPONSE_SNIPPET_CHARS = 4000
const DEFAULT_JUDGE_TIMEOUT_MS = 30_000
const DEFAULT_JUDGE_MAX_TOKENS = 4096

function newGoalState(text: string, maxTurns?: number): GoalState {
  return {
    text: text.trim(),
    status: "active",
    turnCount: 0,
    maxTurns: maxTurns ?? DEFAULT_MAX_TURNS,
    subgoals: [],
    createdAt: Date.now(),
    lastTurnAt: 0,
    consecutiveParseFailures: 0,
    pendingContinuation: false,
    _loopRequested: true,
  }
}

// ── Helpers ──────────────────────────────────────────────────────────────────

function truncate(text: string, limit: number): string {
  if (!text) return ""
  if (text.length <= limit) return text
  return text.slice(0, limit) + "… [truncated]"
}

function renderSubgoalsBlock(subgoals: string[]): string {
  if (!subgoals.length) return ""
  return subgoals.map((s, i) => `- ${i + 1}. ${s}`).join("\n")
}

// ── Errors ───────────────────────────────────────────────────────────────────

export class GoalManagerError extends Error {
  constructor(message: string) {
    super(message)
    this.name = "GoalManagerError"
  }
}

// ── Judge (LLM) ──────────────────────────────────────────────────────────────

const JUDGE_SYSTEM_PROMPT = `You are a strict judge evaluating whether an autonomous agent has achieved a user's stated goal. You receive the goal text and the agent's most recent response. Your only job is to decide whether the goal is fully satisfied based on that response.

A goal is DONE only when:
- The response explicitly confirms the goal was completed, OR
- The response clearly shows the final deliverable was produced, OR
- The response explains the goal is unachievable / blocked / needs user input (treat this as DONE with reason describing the block).

Otherwise the goal is NOT done — CONTINUE.

Reply ONLY with a single JSON object on one line:
{"done": <true|false>, "reason": "<one-sentence rationale>"}`

function buildJudgeUserPrompt(
  goal: string,
  response: string,
  subgoals: string[],
): string {
  const cleanSubgoals = subgoals.filter((s) => s.trim())
  const currentTime = new Date().toISOString()
  const truncatedResponse = truncate(response, JUDGE_RESPONSE_SNIPPET_CHARS)
  const truncatedGoal = truncate(goal, 2000)

  if (cleanSubgoals.length) {
    const subgoalsBlock = renderSubgoalsBlock(cleanSubgoals)
    return `Goal:\n${truncatedGoal}\n\nAdditional criteria the user added mid-loop (all must also be satisfied for the goal to be DONE):\n${truncate(subgoalsBlock, 2000)}\n\nAgent's most recent response:\n${truncatedResponse}\n\nCurrent time: ${currentTime}\n\nDecision: For each numbered criterion above, find concrete evidence in the agent's response that the criterion is satisfied. Do not accept generic phrases like 'all requirements met' or 'implying it was done' — require specific evidence (a file contents excerpt, an output line, a command result). If ANY criterion lacks specific evidence in the response, the goal is NOT done — return CONTINUE.\n\nIs the goal AND every additional criterion satisfied?`
  }

  return `Goal:\n${truncatedGoal}\n\nAgent's most recent response:\n${truncatedResponse}\n\nCurrent time: ${currentTime}\n\nIs the goal satisfied?`
}

function parseJudgeResponse(raw: string): { done: boolean; reason: string; parseFailed: boolean } {
  if (!raw) return { done: false, reason: "judge returned empty response", parseFailed: true }

  let text = raw.trim()

  // Strip markdown code fences
  if (text.startsWith("```")) {
    text = text.replace(/^```\w*\n?/, "").replace(/```$/, "").trim()
  }

  // First try: parse the whole blob
  let data: any = null
  try {
    data = JSON.parse(text)
  } catch {
    // Second try: pull the first JSON object out
    const match = text.match(/\{[\s\S]*?\}/)
    if (match) {
      try {
        data = JSON.parse(match[0])
      } catch {
        data = null
      }
    }
  }

  if (!data || typeof data !== "object") {
    return { done: false, reason: `judge reply was not JSON: ${truncate(raw, 200)}`, parseFailed: true }
  }

  const doneVal = data.done
  const done = typeof doneVal === "string" ? doneVal.trim().toLowerCase() === "true" : Boolean(doneVal)
  const reason = (data.reason || "no reason provided").toString().trim()
  return { done, reason: reason || "no reason provided", parseFailed: false }
}

async function judgeLLM(
  goal: string,
  lastResponse: string,
  subgoals: string[],
): Promise<{ done: boolean; reason: string; parseFailed: boolean }> {
  if (!goal.trim()) return { done: false, reason: "empty goal", parseFailed: false }
  if (!lastResponse.trim()) return { done: false, reason: "empty response (nothing to evaluate)", parseFailed: false }

  // Resolve judge model: small_model from config
  const cfg = await Config.get()
  const defaultModel = await Provider.defaultModel()
  const model =
    (await Provider.getSmallModel(defaultModel.providerID)) ??
    (await Provider.getModel(defaultModel.providerID, defaultModel.modelID))

  if (!model) {
    return { done: false, reason: "no model configured for judge", parseFailed: false }
  }

  const language = await Provider.getLanguage(model)

  try {
    const result = await generateText({
      model: language,
      temperature: 0,
      maxOutputTokens: DEFAULT_JUDGE_MAX_TOKENS,
      providerOptions: ProviderTransform.providerOptions(
        model,
        mergeDeep(ProviderTransform.smallOptions(model), model.options),
      ),
      maxRetries: 3,
      system: JUDGE_SYSTEM_PROMPT,
      messages: [{ role: "user" as const, content: buildJudgeUserPrompt(goal, lastResponse, subgoals) }],
      abortSignal: AbortSignal.timeout(DEFAULT_JUDGE_TIMEOUT_MS),
    })

    return parseJudgeResponse(result.text)
  } catch (err: any) {
    // Fail-open: any error → continue (network, timeout, etc.)
    const reason = err?.name === "TimeoutError"
      ? "judge timeout"
      : `judge error: ${err?.name || "unknown"}`
    return { done: false, reason, parseFailed: false }
  }
}

// ── Judge (heuristic) ────────────────────────────────────────────────────────

interface JudgeVerdict {
  done: boolean
  reason: string
  parseFailed: boolean
}

function judgeHeuristic(response: string): JudgeVerdict {
  if (!response || response.trim().length < 50) {
    return { done: false, reason: "No meaningful response to evaluate", parseFailed: false }
  }

  const lower = response.toLowerCase()

  const donePatterns = [
    /\b(?:task\s+completed|goal\s+achieved|done|finished|all\s+done)\b/i,
    /\b(?:successfully\s+(?:completed|finished|implemented|deployed|built))\b/i,
    /\b(?:everything\s+is\s+(?:done|complete|ready|set|working))\b/i,
    /\b(?:that\s+completes|this\s+completes|completes\s+the)\b/i,
    /\b(?:no\s+further\s+(?:changes|tasks|actions|steps|work))\b/i,
  ]

  if (donePatterns.some((p) => p.test(lower))) {
    return { done: true, reason: "Assistant indicates task completion", parseFailed: false }
  }

  const wipPatterns = [
    /\b(?:working\s+on|still\s+working|next\s+step|what\s+next|let\s+me\s+continue)\b/i,
    /\b(?:to\s+do|remaining|pending|not\s+yet|in\s+progress|wip)\b/i,
    /\b(?:i\s+need\s+to|i\s+will\s+(?:continue|keep|now\s+work|implement|fix)|should\s+(?:next|also))\b/i,
  ]

  if (wipPatterns.some((p) => p.test(lower))) {
    return { done: false, reason: "Assistant still working on task", parseFailed: false }
  }

  return { done: false, reason: "Unclear if complete — continuing", parseFailed: false }
}

async function judgeGoal(
  goal: string,
  lastResponse: string,
  subgoals: string[],
): Promise<JudgeVerdict> {
  // Try LLM judge first; fall back to heuristic if no small_model configured
  try {
    const cfg = await Config.get()
    if (cfg.small_model) {
      return await judgeLLM(goal, lastResponse, subgoals)
    }
  } catch {
    // Config read failed — fall through to heuristic
  }
  return judgeHeuristic(lastResponse)
}

// ── Continuation Prompt ──────────────────────────────────────────────────────

function buildContinuationPrompt(state: GoalState): string {
  if (state.subgoals.length > 0) {
    return `[Continuing toward your standing goal]
Goal: ${state.text}

Additional criteria the user added mid-loop:
${renderSubgoalsBlock(state.subgoals)}

Continue working toward the goal AND all additional criteria. Take the next concrete step. If you believe the goal and every additional criterion are complete, state so explicitly and stop. If you are blocked and need input from the user, say so clearly and stop.`
  }

  return `[Continuing toward your standing goal]
Goal: ${state.text}

Continue working toward this goal. Take the next concrete step. If you believe the goal is complete, state so explicitly and stop. If you are blocked and need input from the user, say so clearly and stop.`
}

// ── GoalManager ──────────────────────────────────────────────────────────────

export const GoalManager = {
  async set(sessionID: string, text: string, maxTurns?: number): Promise<GoalState> {
    const existing = await GoalStore.load(sessionID)
    if (existing && existing.status !== "cleared" && existing.status !== "done") {
      throw new GoalManagerError("A goal is already active. Use /goal clear first.")
    }
    const state = newGoalState(text, maxTurns)
    await GoalStore.save(sessionID, state)
    return state
  },

  async clear(sessionID: string): Promise<void> {
    const state = await GoalStore.load(sessionID)
    if (state) {
      state.status = "cleared"
      await GoalStore.save(sessionID, state)
    }
  },

  async pause(sessionID: string, reason: string = "user-paused"): Promise<GoalState> {
    const state = await GoalStore.load(sessionID)
    if (!state) throw new GoalManagerError("No goal set. Use /goal \"<goal>\" to set one.")
    state.status = "paused"
    state.pausedReason = reason
    await GoalStore.save(sessionID, state)
    return state
  },

  async resume(sessionID: string, resetBudget?: boolean): Promise<GoalState> {
    const state = await GoalStore.load(sessionID)
    if (!state) throw new GoalManagerError("No goal set. Use /goal \"<goal>\" to set one.")
    state.status = "active"
    state.pausedReason = undefined
    state._loopRequested = true
    if (resetBudget) state.turnCount = 0
    await GoalStore.save(sessionID, state)
    return state
  },

  async setPendingContinuation(sessionID: string): Promise<void> {
    const state = await GoalStore.load(sessionID)
    if (state) {
      state.pendingContinuation = true
      await GoalStore.save(sessionID, state)
    }
  },

  /** Check if a continuation turn is expected without consuming the marker. */
  async isPendingContinuation(sessionID: string): Promise<boolean> {
    const state = await GoalStore.load(sessionID)
    if (!state) return false
    return state.pendingContinuation || state._loopRequested
  },

  /** Read and clear continuation marker. Returns true if this turn was a continuation. */
  async consumeContinuationMarker(sessionID: string): Promise<boolean> {
    const state = await GoalStore.load(sessionID)
    if (!state) return false
    const was = state.pendingContinuation || state._loopRequested
    state.pendingContinuation = false
    state._loopRequested = false
    await GoalStore.save(sessionID, state)
    return was
  },

  async markDone(sessionID: string, reason: string): Promise<void> {
    const state = await GoalStore.load(sessionID)
    if (!state) return
    state.status = "done"
    state.lastVerdict = "done"
    state.lastReason = reason
    await GoalStore.save(sessionID, state)
  },

  async get(sessionID: string): Promise<GoalState | undefined> {
    return GoalStore.load(sessionID)
  },

  async statusLine(sessionID: string): Promise<string> {
    const state = await GoalStore.load(sessionID)
    if (!state) return "No goal set."
    const icons: Record<string, string> = { active: "🎯", paused: "⏸️", done: "✅", cleared: "🗑️" }
    const icon = icons[state.status] ?? "❓"
    const subinfo = state.subgoals.length > 0 ? ` [${state.subgoals.length} subgoal(s)]` : ""
    const turninfo = state.status === "active" ? ` (turn ${state.turnCount}/${state.maxTurns})` : ""
    const verdict = state.lastVerdict ? ` — ${state.lastVerdict}` : ""
    return `${icon} Goal [${state.status}]${subinfo}${turninfo}: ${state.text}${verdict}`
  },

  async addSubgoal(sessionID: string, text: string): Promise<void> {
    const state = await GoalStore.load(sessionID)
    if (!state) throw new GoalManagerError("No goal set.")
    state.subgoals.push(text.trim())
    await GoalStore.save(sessionID, state)
  },

  async removeSubgoal(sessionID: string, index: number): Promise<void> {
    const state = await GoalStore.load(sessionID)
    if (!state) throw new GoalManagerError("No goal set.")
    if (index < 0 || index >= state.subgoals.length) {
      throw new GoalManagerError(`Index ${index} out of range (0-${state.subgoals.length - 1})`)
    }
    state.subgoals.splice(index, 1)
    await GoalStore.save(sessionID, state)
  },

  async clearSubgoals(sessionID: string): Promise<void> {
    const state = await GoalStore.load(sessionID)
    if (!state) throw new GoalManagerError("No goal set.")
    state.subgoals = []
    await GoalStore.save(sessionID, state)
  },

  /** Called after each agent turn completes. Evaluates the goal and returns continuation info. */
  async evaluateAfterTurn(
    sessionID: string,
    lastResponse: string,
    userInitiated: boolean = true,
  ): Promise<{
    shouldContinue: boolean
    continuationPrompt: string | null
    goal: GoalState | null
  }> {
    const state = await GoalStore.load(sessionID)
    if (!state || state.status !== "active") {
      return { shouldContinue: false, continuationPrompt: null, goal: state ?? null }
    }

    state.turnCount += 1
    state.lastTurnAt = Date.now()

    // Budget exhausted → auto-pause
    if (state.turnCount >= state.maxTurns) {
      state.status = "paused"
      state.pausedReason = `turn budget exhausted (${state.turnCount}/${state.maxTurns})`
      await GoalStore.save(sessionID, state)
      return { shouldContinue: false, continuationPrompt: null, goal: state }
    }

    // Judge the response (LLM with heuristic fallback)
    const verdict = await judgeGoal(state.text, lastResponse, state.subgoals)
    state.lastVerdict = verdict.reason
    state.lastReason = verdict.reason

    if (verdict.parseFailed) {
      state.consecutiveParseFailures += 1
    } else {
      state.consecutiveParseFailures = 0
    }

    // Consecutive parse failures → auto-pause
    if (state.consecutiveParseFailures >= DEFAULT_MAX_CONSECUTIVE_PARSE_FAILURES) {
      state.status = "paused"
      state.pausedReason = `judge returned unparseable output ${state.consecutiveParseFailures} turns in a row`
      await GoalStore.save(sessionID, state)
      return { shouldContinue: false, continuationPrompt: null, goal: state }
    }

    // Done!
    if (verdict.done) {
      state.status = "done"
      state.lastReason = verdict.reason
      await GoalStore.save(sessionID, state)
      return { shouldContinue: false, continuationPrompt: null, goal: state }
    }

    // User-initiated turn (real user message): don't auto-continue — the
    // user's message takes priority. Loop-start (after /goal or /resume)
    // and continuation turns are detected via the pendingContinuation /
    // _loopRequested flags consumed before this call.
    if (userInitiated) {
      await GoalStore.save(sessionID, state)
      return { shouldContinue: false, continuationPrompt: null, goal: state }
    }

    await GoalStore.save(sessionID, state)

    return {
      shouldContinue: true,
      continuationPrompt: buildContinuationPrompt(state),
      goal: state,
    }
  },
}
