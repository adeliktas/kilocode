import type { GoalState } from "./index"
import { read, write, remove } from "@/storage/storage"

const GOAL_PREFIX = "goal"

function key(sessionID: string): string[] {
  return [GOAL_PREFIX, sessionID]
}

export const GoalStore = {
  async load(sessionID: string): Promise<GoalState | undefined> {
    try {
      const data = await read<GoalState>(key(sessionID))
      if (!data || !data.text) return undefined
      return data
    } catch {
      return undefined
    }
  },

  async save(sessionID: string, state: GoalState): Promise<void> {
    await write(key(sessionID), state)
  },

  async clear(sessionID: string): Promise<void> {
    await remove(key(sessionID))
  },
}
