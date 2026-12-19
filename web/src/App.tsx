import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Bell,
  Calendar,
  Check,
  CheckCircle2,
  Clock,
  ExternalLink,
  ListTodo,
  Mic,
  Pencil,
  Plus,
  Send,
  Settings,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import {
  api,
  ChatItem,
  ReminderItem,
  ScheduleResponse,
  SettingsResponse,
  ShortcutItem,
  TaskItem,
  VoiceStatus,
} from './api';

type TabKey = 'schedule' | 'tasks' | 'reminders' | 'shortcuts';

interface SpeechRecognitionInstance {
  lang: string;
  interimResults: boolean;
  maxAlternatives: number;
  start: () => void;
  stop: () => void;
  onresult: ((event: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
}

declare global {
  interface Window {
    SpeechRecognition?: new () => SpeechRecognitionInstance;
    webkitSpeechRecognition?: new () => SpeechRecognitionInstance;
  }
}

export default function App() {
  const [history, setHistory] = useState<ChatItem[]>([]);
  const [tasks, setTasks] = useState<TaskItem[]>([]);
  const [reminders, setReminders] = useState<ReminderItem[]>([]);
  const [schedule, setSchedule] = useState<ScheduleResponse | null>(null);
  const [shortcuts, setShortcuts] = useState<ShortcutItem[]>([]);
  const [settings, setSettings] = useState<SettingsResponse | null>(null);
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatus>({
    is_speaking: false,
    is_listening: false,
    voice_mode_active: false,
    tts_enabled: true,
    last_transcript: '',
    last_reply: '',
    last_error: null,
  });

  const [activeTab, setActiveTab] = useState<TabKey>('schedule');
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [streamingReply, setStreamingReply] = useState('');
  const [streamingPrompt, setStreamingPrompt] = useState('');
  const [browserListening, setBrowserListening] = useState(false);
  const [browserSpeaking, setBrowserSpeaking] = useState(false);
  const [continuousVoiceActive, setContinuousVoiceActive] = useState(false);
  const [micUnavailable, setMicUnavailable] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [reminderAlert, setReminderAlert] = useState<{ id: number; message: string } | null>(null);
  const [showSettings, setShowSettings] = useState(false);
  const [confirmShortcut, setConfirmShortcut] = useState<ShortcutItem | null>(null);

  // Task form state
  const [newTaskText, setNewTaskText] = useState('');
  const [newTaskStart, setNewTaskStart] = useState('09:00');
  const [newTaskEnd, setNewTaskEnd] = useState('10:00');
  const [editingTaskId, setEditingTaskId] = useState<number | null>(null);
  const [editingTaskText, setEditingTaskText] = useState('');

  // Reminder form state
  const [newReminderMsg, setNewReminderMsg] = useState('');
  const [newReminderAt, setNewReminderAt] = useState('');

  const recognitionRef = useRef<SpeechRecognitionInstance | null>(null);
  const continuousVoiceRef = useRef(false);
  const isThinkingRef = useRef(false);
  const isSpeakingRef = useRef(false);
  const pendingUtterancesRef = useRef(0);
  const startingRecRef = useRef(false);
  const restartTimerRef = useRef<number | null>(null);
  const lastTranscriptRef = useRef<{ text: string; at: number }>({ text: '', at: 0 });
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const lastSpokenRef = useRef<{ text: string; at: number }>({ text: '', at: 0 });
  const seenReminderIdsRef = useRef<Set<number>>(
    (() => {
      try {
        const raw = localStorage.getItem('futureself_seen_reminders');
        const arr = raw ? (JSON.parse(raw) as number[]) : [];
        return new Set(Array.isArray(arr) ? arr : []);
      } catch {
        return new Set<number>();
      }
    })(),
  );
  const voiceModeActiveRef = useRef(false);

  const loadAll = useCallback(async () => {
    try {
      const [h, t, r, s, sc, cfg, vs] = await Promise.all([
        api.getHistory(),
        api.getTasks(),
        api.getReminders(),
        api.getSchedule(),
        api.getShortcuts(),
        api.getSettings(),
        api.getVoiceStatus(),
      ]);
      setHistory(h.history);
      setTasks(t.tasks);
      setReminders(r.reminders);
      setSchedule(s);
      setShortcuts(sc.shortcuts);
      setSettings(cfg);
      setVoiceStatus(vs);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to connect to backend');
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [history]);

  // Smart polling: pauses when tab is hidden, polls faster only during active voice mode
  useEffect(() => {
    const timer = setInterval(async () => {
      if (document.hidden) return;
      try {
        const [vs, rem, sched] = await Promise.all([
          api.getVoiceStatus(),
          api.getReminders(),
          api.getSchedule(),
        ]);
        setVoiceStatus(vs);
        voiceModeActiveRef.current = vs.voice_mode_active;
        setReminders(rem.reminders);
        setSchedule(sched);

        if (vs.voice_mode_active) {
          const [h, t] = await Promise.all([api.getHistory(), api.getTasks()]);
          setHistory(h.history);
          setTasks(t.tasks);
        }

        for (const trig of rem.recent_triggered) {
          if (!seenReminderIdsRef.current.has(trig.id)) {
            seenReminderIdsRef.current.add(trig.id);
            try {
              localStorage.setItem(
                'futureself_seen_reminders',
                JSON.stringify(Array.from(seenReminderIdsRef.current).slice(-50)),
              );
            } catch {
              // Ignore storage quota errors
            }
            setReminderAlert({ id: trig.id, message: `Reminder: ${trig.message}` });
          }
        }
      } catch {
        // Ignore transient polling errors
      }
    }, 5000);
    return () => clearInterval(timer);
  }, []);

  const clearRestartTimer = useCallback(() => {
    if (restartTimerRef.current !== null) {
      window.clearTimeout(restartTimerRef.current);
      restartTimerRef.current = null;
    }
  }, []);

  const stopContinuousVoice = useCallback(() => {
    continuousVoiceRef.current = false;
    setContinuousVoiceActive(false);
    clearRestartTimer();
    startingRecRef.current = false;
    if (recognitionRef.current) {
      try {
        recognitionRef.current.onresult = null;
        recognitionRef.current.onerror = null;
        recognitionRef.current.onend = null;
        recognitionRef.current.stop();
      } catch {
        // Ignore stop errors
      }
      recognitionRef.current = null;
    }
    setBrowserListening(false);
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    pendingUtterancesRef.current = 0;
    isSpeakingRef.current = false;
    setBrowserSpeaking(false);
  }, [clearRestartTimer]);

  useEffect(() => {
    return () => {
      stopContinuousVoice();
    };
  }, [stopContinuousVoice]);

  const scheduleNextListenRef = useRef<(delayMs?: number) => void>(() => {});

  const speakInBrowserIfNeeded = useCallback(
    (text: string, queueMode = false) => {
      if (!settings?.tts_enabled) return;
      const clean = text.replace(/\*\*/g, '').replace(/`/g, '').trim();
      if (!clean) return;
      const now = Date.now();
      if (lastSpokenRef.current.text === clean && now - lastSpokenRef.current.at < 4000) {
        return; // Prevent duplicate spoken responses
      }
      lastSpokenRef.current = { text: clean, at: now };

      if ('speechSynthesis' in window) {
        if (!queueMode) {
          window.speechSynthesis.cancel();
          pendingUtterancesRef.current = 0;
        }
        const utter = new SpeechSynthesisUtterance(clean);
        if (/[\u0A80-\u0AFF]/.test(clean)) {
          utter.lang = 'gu-IN';
        } else if (/[\u0900-\u097F]/.test(clean)) {
          utter.lang = 'hi-IN';
        } else {
          utter.lang = 'en-IN';
        }
        pendingUtterancesRef.current += 1;
        isSpeakingRef.current = true;
        setBrowserSpeaking(true);

        const onFinish = () => {
          pendingUtterancesRef.current = Math.max(0, pendingUtterancesRef.current - 1);
          if (pendingUtterancesRef.current === 0) {
            isSpeakingRef.current = false;
            setBrowserSpeaking(false);
            if (continuousVoiceRef.current && !isThinkingRef.current) {
              scheduleNextListenRef.current(350);
            }
          }
        };
        utter.onend = onFinish;
        utter.onerror = onFinish;
        window.speechSynthesis.speak(utter);
      }
    },
    [settings?.tts_enabled],
  );

  const handleSend = useCallback(
    async (overrideMessage?: string, speakBackend = false) => {
      const text = (overrideMessage ?? input).trim();
      if (!text || isThinkingRef.current) return;

      setErrorMsg(null);
      if (!overrideMessage) setInput('');
      isThinkingRef.current = true;
      setSending(true);
      setStreamingPrompt(text);
      setStreamingReply('');

      let spokenCursor = 0;
      let startedEarlySpeech = false;

      try {
        const res = await api.streamChat(text, settings?.ai_provider, speakBackend, (partial) => {
          setStreamingReply(partial);
          if (!speakBackend && settings?.tts_enabled) {
            const unspoken = partial.slice(spokenCursor);
            const match = unspoken.match(/[.!?।\n]\s+/);
            if (match && match.index !== undefined) {
              const endIdx = match.index + match[0].length;
              const sentence = unspoken.slice(0, endIdx).trim();
              if (sentence.length >= 12) {
                speakInBrowserIfNeeded(sentence, startedEarlySpeech);
                startedEarlySpeech = true;
                spokenCursor += endIdx;
              }
            }
          }
        });
        setHistory((prev) => [...prev, res]);
        setStreamingReply('');
        setStreamingPrompt('');
        if (res.open_url) {
          window.open(res.open_url, '_blank', 'noopener,noreferrer');
        }
        if (!speakBackend && settings?.tts_enabled) {
          const remaining = res.response.slice(spokenCursor).trim();
          if (remaining) {
            speakInBrowserIfNeeded(remaining, startedEarlySpeech);
          } else if (!startedEarlySpeech) {
            speakInBrowserIfNeeded(res.response, false);
          }
        }
        if (res.state_changed) {
          void Promise.all([api.getTasks(), api.getReminders(), api.getSchedule()]).then(([t, r, s]) => {
            setTasks(t.tasks);
            setReminders(r.reminders);
            setSchedule(s);
          });
        }
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Failed to send message');
      } finally {
        isThinkingRef.current = false;
        setSending(false);
        setStreamingReply('');
        setStreamingPrompt('');
        if (continuousVoiceRef.current && !isSpeakingRef.current && !window.speechSynthesis?.speaking) {
          scheduleNextListenRef.current(350);
        }
      }
    },
    [input, settings?.ai_provider, settings?.tts_enabled, speakInBrowserIfNeeded],
  );

  const handleConfirmInline = async (confId: string, approved: boolean) => {
    try {
      const res = await api.confirmAction(confId, approved);
      setHistory((prev) =>
        prev.map((item) =>
          item.pending_confirmation?.id === confId
            ? { ...item, pending_confirmation: null, response: `${item.response}\n\n${res.message}` }
            : item,
        ),
      );
      const [t, s] = await Promise.all([api.getTasks(), api.getSchedule()]);
      setTasks(t.tasks);
      setSchedule(s);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Confirmation failed');
    }
  };

  const handleServerMicLoop = useCallback(async () => {
    while (continuousVoiceRef.current) {
      if (isThinkingRef.current || isSpeakingRef.current) {
        await new Promise((r) => setTimeout(r, 250));
        continue;
      }
      setBrowserListening(true);
      try {
        const res = await api.voiceListen(false);
        setBrowserListening(false);
        if (!continuousVoiceRef.current) break;
        if (res.error) {
          if (res.error.toLowerCase().includes('microphone')) {
            setMicUnavailable(true);
            setErrorMsg(res.error);
            stopContinuousVoice();
            break;
          }
          await new Promise((r) => setTimeout(r, 500));
          continue;
        }
        if (res.transcript) {
          await handleSend(res.transcript, false);
        }
      } catch {
        setBrowserListening(false);
        setMicUnavailable(true);
        stopContinuousVoice();
        break;
      }
    }
  }, [handleSend, stopContinuousVoice]);

  const startContinuousListening = useCallback(() => {
    if (!continuousVoiceRef.current) return;
    if (isThinkingRef.current || isSpeakingRef.current || startingRecRef.current || recognitionRef.current) {
      return;
    }

    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      if (voiceStatus.mode === 'browser') {
        setMicUnavailable(true);
        stopContinuousVoice();
        setErrorMsg('Browser speech recognition is not supported here. Please use Chrome or Edge over HTTPS.');
        return;
      }
      void handleServerMicLoop();
      return;
    }

    startingRecRef.current = true;
    try {
      const rec = new SpeechRec();
      recognitionRef.current = rec;
      rec.lang = 'en-IN';
      rec.interimResults = false;
      rec.maxAlternatives = 1;
      let hadErrorDelay = 350;

      rec.onresult = (event) => {
        const transcript = event.results[0]?.[0]?.transcript?.trim();
        setBrowserListening(false);
        recognitionRef.current = null;
        if (!transcript || !continuousVoiceRef.current) return;

        const now = Date.now();
        if (lastTranscriptRef.current.text === transcript && now - lastTranscriptRef.current.at < 3000) {
          return; // Prevent duplicate transcript processing
        }
        lastTranscriptRef.current = { text: transcript, at: now };
        void handleSend(transcript, false);
      };

      rec.onerror = (ev) => {
        setBrowserListening(false);
        recognitionRef.current = null;
        if (ev.error === 'not-allowed' || ev.error === 'audio-capture' || ev.error === 'service-not-allowed') {
          setMicUnavailable(true);
          stopContinuousVoice();
          setErrorMsg(
            ev.error === 'audio-capture'
              ? 'No microphone device found. Please check your microphone connection.'
              : 'Microphone permission denied. Please allow microphone access in your browser.',
          );
          return;
        }
        // Recoverable errors (e.g. 'no-speech', 'aborted', 'network')
        hadErrorDelay = ev.error === 'no-speech' ? 350 : 1000;
      };

      rec.onend = () => {
        startingRecRef.current = false;
        setBrowserListening(false);
        recognitionRef.current = null;
        if (continuousVoiceRef.current && !isThinkingRef.current && !isSpeakingRef.current) {
          scheduleNextListenRef.current(hadErrorDelay);
        }
      };

      setBrowserListening(true);
      rec.start();
    } catch {
      startingRecRef.current = false;
      setBrowserListening(false);
      recognitionRef.current = null;
      setMicUnavailable(true);
      stopContinuousVoice();
    } finally {
      startingRecRef.current = false;
    }
  }, [handleSend, handleServerMicLoop, stopContinuousVoice]);

  useEffect(() => {
    scheduleNextListenRef.current = (delayMs = 350) => {
      clearRestartTimer();
      if (!continuousVoiceRef.current) return;
      restartTimerRef.current = window.setTimeout(() => {
        restartTimerRef.current = null;
        startContinuousListening();
      }, delayMs);
    };
  }, [clearRestartTimer, startContinuousListening]);

  const handleVoiceMic = () => {
    setErrorMsg(null);
    setMicUnavailable(false);
    if (continuousVoiceRef.current) {
      stopContinuousVoice();
    } else {
      continuousVoiceRef.current = true;
      setContinuousVoiceActive(true);
      startContinuousListening();
    }
  };

  const toggleTTS = async () => {
    if (!settings) return;
    try {
      const updated = await api.updateSettings({ tts_enabled: !settings.tts_enabled });
      setSettings(updated);
      if (!updated.tts_enabled && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to update TTS setting');
    }
  };

  const switchProvider = async (provider: 'gemini' | 'ollama') => {
    setErrorMsg(null);
    try {
      const updated = await api.updateSettings({ ai_provider: provider });
      setSettings(updated);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to switch AI provider');
    }
  };

  const handleAddTask = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTaskText.trim()) return;
    try {
      const created = await api.createTask(newTaskText.trim(), newTaskStart, newTaskEnd);
      setTasks((prev) => [...prev, created]);
      setNewTaskText('');
      setSchedule(await api.getSchedule());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to add task');
    }
  };

  const handleToggleTask = async (task: TaskItem) => {
    try {
      const updated = await api.updateTask(task.id, { done: !task.done });
      setTasks((prev) => prev.map((t) => (t.id === task.id ? updated : t)));
      setSchedule(await api.getSchedule());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to update task');
    }
  };

  const handleSaveTaskEdit = async (id: number) => {
    if (!editingTaskText.trim()) return;
    try {
      const updated = await api.updateTask(id, { task: editingTaskText.trim() });
      setTasks((prev) => prev.map((t) => (t.id === id ? updated : t)));
      setEditingTaskId(null);
      setSchedule(await api.getSchedule());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to edit task');
    }
  };

  const handleDeleteTask = async (id: number) => {
    try {
      await api.deleteTask(id);
      setTasks((prev) => prev.filter((t) => t.id !== id));
      setSchedule(await api.getSchedule());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to delete task');
    }
  };

  const handleAddReminder = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newReminderMsg.trim() || !newReminderAt) return;
    try {
      const created = await api.createReminder({
        message: newReminderMsg.trim(),
        remind_at: newReminderAt,
      });
      setReminders((prev) => [...prev, created]);
      setNewReminderMsg('');
      setNewReminderAt('');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to create reminder');
    }
  };

  const handleQuickReminder = async (seconds: number) => {
    const msg = newReminderMsg.trim() || 'Take a quick break & drink water';
    try {
      const created = await api.createReminder({ message: msg, delay_seconds: seconds });
      setReminders((prev) => [...prev, created]);
      setNewReminderMsg('');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to create quick reminder');
    }
  };

  const handleDeleteReminder = async (id: number) => {
    try {
      await api.deleteReminder(id);
      setReminders((prev) => prev.filter((r) => r.id !== id));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to delete reminder');
    }
  };

  const handleOpenShortcutConfirmed = async () => {
    if (!confirmShortcut) return;
    try {
      const res = await api.openShortcut(confirmShortcut.key);
      if (res.url) {
        window.open(res.url, '_blank', 'noopener,noreferrer');
      }
      setConfirmShortcut(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to open shortcut');
    }
  };

  const isListening = browserListening || voiceStatus.is_listening;
  const isSpeaking = browserSpeaking || voiceStatus.is_speaking;
  const voiceStateLabel = micUnavailable
    ? 'Microphone unavailable'
    : isListening
      ? continuousVoiceActive
        ? 'Voice ON • Listening...'
        : 'Listening...'
      : sending
        ? 'Thinking...'
        : isSpeaking
          ? 'Speaking...'
          : continuousVoiceActive
            ? 'Voice ON'
            : 'Tap to speak';
  const voiceStateClass = micUnavailable
    ? 'error'
    : isListening
      ? 'listening'
      : sending
        ? 'thinking'
        : isSpeaking
          ? 'speaking'
          : continuousVoiceActive
            ? 'listening'
            : 'idle';
  const activeProviderStatus =
    settings?.ai_provider === 'ollama' ? settings.providers.ollama : settings?.providers.gemini;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Sparkles size={20} />
          </div>
          <div>
            <h1>FutureSelf AI</h1>
            <p>
              {schedule
                ? `${schedule.current_date} • ${schedule.current_time}`
                : 'Personal Voice & Text Assistant'}
            </p>
          </div>
        </div>

        <div className="topbar-controls">
          <span className="status-pill ok">Ready</span>

          {settings && (
            <span className={`status-pill ${activeProviderStatus?.available ? 'ok' : 'warn'}`}>
              {settings.ai_provider === 'gemini'
                ? `Gemini (${settings.providers.gemini.model})`
                : 'Ollama Llama 3'}
            </span>
          )}

          <button className="btn btn-icon" onClick={toggleTTS} title="Toggle spoken responses">
            {settings?.tts_enabled ? <Volume2 size={16} /> : <VolumeX size={16} />}
          </button>

          <button className="btn" onClick={() => setShowSettings(true)}>
            <Settings size={15} />
            Settings
          </button>
        </div>
      </header>

      {errorMsg && (
        <div className="banner banner-error">
          <span>{errorMsg}</span>
          <button className="btn btn-icon" onClick={() => setErrorMsg(null)}>
            <X size={14} />
          </button>
        </div>
      )}

      {reminderAlert && (
        <div className="banner banner-reminder">
          <span>
            <Bell size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            {reminderAlert.message}
          </span>
          <button
            className="btn btn-icon"
            onClick={async () => {
              const id = reminderAlert.id;
              setReminderAlert(null);
              try {
                await api.ackReminder(id);
              } catch {
                // Ignore if already deleted
              }
            }}
          >
            <X size={14} />
          </button>
        </div>
      )}

      <main className="main-grid">
        {/* LEFT: AI CHAT + VOICE */}
        <section className="panel">
          <div className="panel-header">
            <h2>
              <Sparkles size={16} color="#38bdf8" />
              Assistant Conversation
            </h2>
            <button
              className="btn"
              onClick={async () => {
                await api.clearHistory();
                setHistory([]);
              }}
            >
              <Trash2 size={14} />
              Clear History
            </button>
          </div>

          <div className="chat-messages">
            {history.length === 0 && (
              <div className="card">
                <h3>Namaste! Welcome to FutureSelf AI</h3>
                <p className="muted">
                  Ask me anything, manage your daily tasks, set reminders, check your schedule, or
                  open shortcuts like YouTube, Google, Wikipedia, or Spotify.
                </p>
              </div>
            )}

            {history.map((item) => (
              <div key={item.id} style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div className="msg-row user">
                  <div className="msg-bubble">{item.message}</div>
                  <span className="msg-meta">You</span>
                </div>

                <div className="msg-row assistant">
                  <div className="msg-bubble">
                    {item.response}
                    {item.pending_confirmation && (
                      <div className="confirm-card">
                        <span>{item.pending_confirmation.label}</span>
                        <button
                          className="btn btn-success"
                          onClick={() => handleConfirmInline(item.pending_confirmation!.id, true)}
                        >
                          <Check size={14} /> Confirm
                        </button>
                        <button
                          className="btn btn-danger"
                          onClick={() => handleConfirmInline(item.pending_confirmation!.id, false)}
                        >
                          <X size={14} /> Cancel
                        </button>
                      </div>
                    )}
                  </div>
                  <span className="msg-meta">
                    FutureSelf AI • {item.provider} ({item.model})
                  </span>
                </div>
              </div>
            ))}

            {sending && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {streamingPrompt && (
                  <div className="msg-row user">
                    <div className="msg-bubble">{streamingPrompt}</div>
                    <span className="msg-meta">You</span>
                  </div>
                )}
                <div className="msg-row assistant">
                  <div className="msg-bubble">
                    {streamingReply || <span className="thinking-indicator">Thinking...</span>}
                  </div>
                </div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          <form
            className="chat-input-bar"
            onSubmit={(e) => {
              e.preventDefault();
              void handleSend();
            }}
          >
            <input
              className="input"
              placeholder="Type your message..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
              disabled={sending}
            />
            <div className="voice-action-wrap">
              <button
                type="button"
                className={`btn mic-btn ${voiceStateClass} ${continuousVoiceActive ? 'active' : ''}`}
                onClick={handleVoiceMic}
                title={continuousVoiceActive ? 'Tap to stop continuous voice' : 'Tap to start continuous voice'}
                aria-label={voiceStateLabel}
              >
                <Mic size={17} />
              </button>
              <span className={`voice-state-text ${voiceStateClass}`}>{voiceStateLabel}</span>
            </div>
            <button type="submit" className="btn btn-primary" disabled={sending || !input.trim()}>
              <Send size={15} />
              Send
            </button>
          </form>
        </section>

        {/* RIGHT: SCHEDULE, TASKS, REMINDERS, SHORTCUTS */}
        <section className="panel">
          <div className="tabs">
            <button
              className={`tab-btn ${activeTab === 'schedule' ? 'active' : ''}`}
              onClick={() => setActiveTab('schedule')}
            >
              <Calendar size={14} /> Schedule
            </button>
            <button
              className={`tab-btn ${activeTab === 'tasks' ? 'active' : ''}`}
              onClick={() => setActiveTab('tasks')}
            >
              <ListTodo size={14} /> Tasks ({tasks.filter((t) => !t.done).length})
            </button>
            <button
              className={`tab-btn ${activeTab === 'reminders' ? 'active' : ''}`}
              onClick={() => setActiveTab('reminders')}
            >
              <Bell size={14} /> Reminders ({reminders.filter((r) => !r.triggered).length})
            </button>
            <button
              className={`tab-btn ${activeTab === 'shortcuts' ? 'active' : ''}`}
              onClick={() => setActiveTab('shortcuts')}
            >
              <ExternalLink size={14} /> Shortcuts
            </button>
          </div>

          <div className="tab-content">
            {activeTab === 'schedule' && schedule && (
              <>
                <div className="card">
                  <h3>
                    <Clock size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
                    Current Focus
                  </h3>
                  {schedule.current_task ? (
                    <p style={{ margin: '4px 0' }}>
                      <strong>{schedule.current_task.task}</strong> ({schedule.current_task.start} –{' '}
                      {schedule.current_task.end})
                    </p>
                  ) : (
                    <p className="muted">No task scheduled for this exact time.</p>
                  )}
                  <p className="muted" style={{ margin: '6px 0 0' }}>
                    {schedule.pending_count} of {schedule.total_count} tasks pending today
                  </p>
                </div>

                <div className="card">
                  <h3>Smart Suggestions</h3>
                  <ul style={{ margin: 0, paddingLeft: 18, display: 'grid', gap: 8 }}>
                    {schedule.suggestions.map((s, i) => (
                      <li key={i} className="muted" style={{ color: '#e2e8f0' }}>
                        {s}
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="card">
                  <h3>Pending Tasks</h3>
                  {schedule.pending_tasks.length === 0 ? (
                    <p className="muted">All tasks completed!</p>
                  ) : (
                    <div style={{ display: 'grid', gap: 8 }}>
                      {schedule.pending_tasks.slice(0, 5).map((t) => (
                        <div key={t.id} className="task-item">
                          <span>
                            {t.start}–{t.end} • {t.task}
                          </span>
                          <button className="btn btn-icon" onClick={() => handleToggleTask(t)}>
                            <CheckCircle2 size={15} />
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </>
            )}

            {activeTab === 'tasks' && (
              <>
                <form className="card" onSubmit={handleAddTask}>
                  <h3>Add Daily Task</h3>
                  <div className="form-row">
                    <input
                      className="input"
                      placeholder="Task title (e.g. Solve 5 DSA problems)"
                      value={newTaskText}
                      onChange={(e) => setNewTaskText(e.target.value)}
                    />
                    <input
                      className="input"
                      type="time"
                      style={{ maxWidth: 115 }}
                      value={newTaskStart}
                      onChange={(e) => setNewTaskStart(e.target.value)}
                    />
                    <input
                      className="input"
                      type="time"
                      style={{ maxWidth: 115 }}
                      value={newTaskEnd}
                      onChange={(e) => setNewTaskEnd(e.target.value)}
                    />
                    <button type="submit" className="btn btn-primary">
                      <Plus size={15} /> Add
                    </button>
                  </div>
                </form>

                <div style={{ display: 'grid', gap: 8 }}>
                  {tasks.map((task) => (
                    <div key={task.id} className={`task-item ${task.done ? 'done' : ''}`}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flex: 1 }}>
                        <input
                          type="checkbox"
                          checked={task.done}
                          onChange={() => handleToggleTask(task)}
                        />
                        {editingTaskId === task.id ? (
                          <input
                            className="input"
                            value={editingTaskText}
                            onChange={(e) => setEditingTaskText(e.target.value)}
                          />
                        ) : (
                          <div>
                            <div className="task-title">{task.task}</div>
                            <div className="muted" style={{ fontSize: 11 }}>
                              {task.start} – {task.end}
                            </div>
                          </div>
                        )}
                      </div>
                      <div style={{ display: 'flex', gap: 6 }}>
                        {editingTaskId === task.id ? (
                          <button
                            className="btn btn-success btn-icon"
                            onClick={() => handleSaveTaskEdit(task.id)}
                          >
                            <Check size={14} />
                          </button>
                        ) : (
                          <button
                            className="btn btn-icon"
                            onClick={() => {
                              setEditingTaskId(task.id);
                              setEditingTaskText(task.task);
                            }}
                          >
                            <Pencil size={14} />
                          </button>
                        )}
                        <button
                          className="btn btn-danger btn-icon"
                          onClick={() => handleDeleteTask(task.id)}
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              </>
            )}

            {activeTab === 'reminders' && (
              <>
                <form className="card" onSubmit={handleAddReminder}>
                  <h3>Create Reminder</h3>
                  <div style={{ display: 'grid', gap: 8 }}>
                    <input
                      className="input"
                      placeholder="Reminder message (e.g. Drink water / Revise Graph)"
                      value={newReminderMsg}
                      onChange={(e) => setNewReminderMsg(e.target.value)}
                    />
                    <div className="form-row">
                      <input
                        className="input"
                        type="datetime-local"
                        value={newReminderAt}
                        onChange={(e) => setNewReminderAt(e.target.value)}
                      />
                      <button type="submit" className="btn btn-primary">
                        <Plus size={15} /> Set Reminder
                      </button>
                    </div>
                    <div className="form-row">
                      <button
                        type="button"
                        className="btn"
                        onClick={() => handleQuickReminder(15)}
                      >
                        In 15s
                      </button>
                      <button
                        type="button"
                        className="btn"
                        onClick={() => handleQuickReminder(300)}
                      >
                        In 5m
                      </button>
                      <button
                        type="button"
                        className="btn"
                        onClick={() => handleQuickReminder(900)}
                      >
                        In 15m
                      </button>
                    </div>
                  </div>
                </form>

                <div style={{ display: 'grid', gap: 8 }}>
                  {reminders.length === 0 && <p className="muted">No reminders yet.</p>}
                  {reminders.map((r) => (
                    <div key={r.id} className="reminder-item">
                      <div>
                        <div>
                          {r.message}{' '}
                          {r.triggered && (
                            <span style={{ color: '#22c55e', fontSize: 12 }}>(Triggered)</span>
                          )}
                        </div>
                        <div className="muted" style={{ fontSize: 11 }}>
                          {new Date(r.remind_at * 1000).toLocaleString()}
                        </div>
                      </div>
                      <button
                        className="btn btn-danger btn-icon"
                        onClick={() => handleDeleteReminder(r.id)}
                      >
                        <Trash2 size={14} />
                      </button>
                    </div>
                  ))}
                </div>
              </>
            )}

            {activeTab === 'shortcuts' && (
              <div className="card">
                <h3>Website & App Shortcuts</h3>
                <p className="muted" style={{ marginBottom: 12 }}>
                  Confirmation is required before opening external websites.
                </p>
                <div className="shortcut-grid">
                  {shortcuts.map((sc) => (
                    <button
                      key={sc.key}
                      className="shortcut-card"
                      onClick={() => setConfirmShortcut(sc)}
                    >
                      <span>{sc.name}</span>
                      <ExternalLink size={16} color="#38bdf8" />
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>
      </main>

      {/* SETTINGS MODAL */}
      {showSettings && settings && (
        <div className="modal-backdrop" onClick={() => setShowSettings(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="row-between">
              <h2 style={{ margin: 0, fontSize: 17 }}>AI Provider & Voice Settings</h2>
              <button className="btn btn-icon" onClick={() => setShowSettings(false)}>
                <X size={16} />
              </button>
            </div>

            <div
              className={`provider-option ${settings.ai_provider === 'gemini' ? 'selected' : ''}`}
              onClick={() => switchProvider('gemini')}
            >
              <div className="row-between">
                <strong>Google Gemini — {settings.providers.gemini.model} (Cloud)</strong>
                <span
                  className={`status-pill ${settings.providers.gemini.available ? 'ok' : 'warn'}`}
                >
                  {settings.providers.gemini.available ? 'Available' : 'Unavailable'}
                </span>
              </div>
              <span className="muted">{settings.providers.gemini.reason}</span>
            </div>

            <div
              className={`provider-option ${settings.ai_provider === 'ollama' ? 'selected' : ''}`}
              onClick={() => switchProvider('ollama')}
            >
              <div className="row-between">
                <strong>Ollama — Llama 3 (Local)</strong>
                <span
                  className={`status-pill ${settings.providers.ollama.available ? 'ok' : 'warn'}`}
                >
                  {settings.providers.ollama.available ? 'Available' : 'Unavailable'}
                </span>
              </div>
              <span className="muted">{settings.providers.ollama.reason}</span>
            </div>

            <div className="row-between">
              <span>Spoken Responses (TTS)</span>
              <button className="btn" onClick={toggleTTS}>
                {settings.tts_enabled ? 'Enabled' : 'Disabled'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* SHORTCUT CONFIRMATION MODAL */}
      {confirmShortcut && (
        <div className="modal-backdrop" onClick={() => setConfirmShortcut(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <h2 style={{ margin: 0, fontSize: 17 }}>Confirm External Action</h2>
            <p className="muted" style={{ margin: 0 }}>
              Open <strong>{confirmShortcut.name}</strong> ({confirmShortcut.url}) in your browser?
            </p>
            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10 }}>
              <button className="btn" onClick={() => setConfirmShortcut(null)}>
                Cancel
              </button>
              <button className="btn btn-primary" onClick={handleOpenShortcutConfirmed}>
                <ExternalLink size={14} /> Open {confirmShortcut.name}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
