export interface ProviderStatus {
  provider: string;
  model: string;
  available: boolean;
  reason: string;
}

export interface SettingsResponse {
  ai_provider: 'gemini' | 'ollama';
  tts_enabled: boolean;
  providers: {
    gemini: ProviderStatus;
    ollama: ProviderStatus;
  };
}

export interface PendingConfirmation {
  id: string;
  action: string;
  label: string;
  payload: Record<string, string>;
}

export interface ChatItem {
  id: number;
  message: string;
  response: string;
  provider: string;
  model: string;
  timestamp: string | null;
  pending_confirmation?: PendingConfirmation | null;
  state_changed?: boolean;
  open_url?: string | null;
}

export interface TaskItem {
  id: number;
  task: string;
  start: string;
  end: string;
  done: boolean;
}

export interface ReminderItem {
  id: number;
  message: string;
  remind_at: number;
  remind_at_iso: string;
  triggered: boolean;
}

export interface ScheduleResponse {
  current_date: string;
  current_time: string;
  current_time_24: string;
  current_task: TaskItem | null;
  pending_count: number;
  total_count: number;
  pending_tasks: TaskItem[];
  suggestions: string[];
}

export interface ShortcutItem {
  key: string;
  name: string;
  url: string;
}

export interface VoiceStatus {
  mode?: 'browser' | 'local';
  is_speaking: boolean;
  is_listening: boolean;
  voice_mode_active: boolean;
  tts_enabled: boolean;
  last_transcript: string;
  last_reply: string;
  last_error: string | null;
}

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const fallback =
      res.status >= 500
        ? `Backend error (${res.status}). Please try again.`
        : `Request failed (${res.status})`;
    throw new Error(data.detail || fallback);
  }
  return data as T;
}

export const api = {
  getSettings: () => request<SettingsResponse>('/api/settings'),
  updateSettings: (payload: { ai_provider?: string; tts_enabled?: boolean }) =>
    request<SettingsResponse>('/api/settings', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getHistory: () => request<{ history: ChatItem[] }>('/api/history'),
  clearHistory: () => request<{ deleted: number }>('/api/history', { method: 'DELETE' }),
  sendChat: (message: string, provider?: string, speak = false) =>
    request<ChatItem>('/api/chat', {
      method: 'POST',
      body: JSON.stringify({ message, provider, speak }),
    }),
  streamChat: async (
    message: string,
    provider: string | undefined,
    speak: boolean,
    onDelta: (partialText: string) => void,
  ): Promise<ChatItem> => {
    const res = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, provider, speak }),
    });
    if (!res.ok || !res.body) {
      return api.sendChat(message, provider, speak);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let accumulated = '';
    let finalItem: ChatItem | null = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n\n');
      buffer = lines.pop() ?? '';
      for (const block of lines) {
        const line = block.trim();
        if (!line.startsWith('data:')) continue;
        const payload = JSON.parse(line.slice(5).trim()) as {
          type: string;
          text?: string;
          item?: ChatItem;
          detail?: string;
        };
        if (payload.type === 'delta' && payload.text) {
          accumulated += payload.text;
          onDelta(accumulated);
        } else if (payload.type === 'done' && payload.item) {
          finalItem = payload.item;
        } else if (payload.type === 'error') {
          throw new Error(payload.detail || 'Streaming error');
        }
      }
    }
    if (!finalItem) {
      throw new Error('Stream ended without final message');
    }
    return finalItem;
  },
  confirmAction: (id: string, approved: boolean) =>
    request<{ ok: boolean; message: string; cancelled?: boolean }>(`/api/confirmations/${id}`, {
      method: 'POST',
      body: JSON.stringify({ approved }),
    }),
  getTasks: () => request<{ tasks: TaskItem[] }>('/api/tasks'),
  createTask: (task: string, start: string, end: string) =>
    request<TaskItem>('/api/tasks', {
      method: 'POST',
      body: JSON.stringify({ task, start, end }),
    }),
  updateTask: (id: number, patch: Partial<TaskItem>) =>
    request<TaskItem>(`/api/tasks/${id}`, {
      method: 'PATCH',
      body: JSON.stringify(patch),
    }),
  deleteTask: (id: number) =>
    request<{ deleted: number }>(`/api/tasks/${id}`, { method: 'DELETE' }),
  getReminders: () =>
    request<{ reminders: ReminderItem[]; recent_triggered: Array<{ id: number; message: string; triggered_at: number }> }>(
      '/api/reminders',
    ),
  createReminder: (payload: { message: string; remind_at?: string; delay_seconds?: number }) =>
    request<ReminderItem>('/api/reminders', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deleteReminder: (id: number) =>
    request<{ deleted: number }>(`/api/reminders/${id}`, { method: 'DELETE' }),
  ackReminder: (id: number) =>
    request<{ acknowledged: number }>(`/api/reminders/${id}/ack`, { method: 'POST' }),
  ackAllReminders: () =>
    request<{ acknowledged_count: number }>('/api/reminders/ack-all', { method: 'POST' }),
  getSchedule: () => request<ScheduleResponse>('/api/schedule'),
  getShortcuts: () => request<{ shortcuts: ShortcutItem[] }>('/api/shortcuts'),
  openShortcut: (key: string) =>
    request<{ opened: boolean; name: string; url: string }>(`/api/shortcuts/${key}/open`, {
      method: 'POST',
      body: JSON.stringify({ confirmed: true }),
    }),
  getVoiceStatus: () => request<VoiceStatus>('/api/voice/status'),
  voiceListen: (speakReply = true) =>
    request<{ transcript: string | null; error: string | null; chat: ChatItem | null }>(
      `/api/voice/listen?speak_reply=${speakReply}`,
      { method: 'POST' },
    ),
  voiceSpeak: (text: string) =>
    request<{ queued: boolean }>('/api/voice/speak', {
      method: 'POST',
      body: JSON.stringify({ text }),
    }),
  voiceStart: () => request<{ started: boolean; message: string }>('/api/voice/start', { method: 'POST' }),
  voiceStop: () => request<{ stopped: boolean; message: string }>('/api/voice/stop', { method: 'POST' }),
};
