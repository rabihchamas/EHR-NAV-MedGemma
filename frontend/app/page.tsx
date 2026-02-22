'use client';

import { useState, useRef, useCallback, useEffect } from 'react';
import BrowserView from './components/BrowserView';
import MissingFieldsDialog from './components/MissingFieldsDialog';
import AgentStatusPanel from './components/AgentStatusPanel';
import ClinicalNoteCard from './components/ClinicalNoteCard';

const API_BASE = 'http://localhost:8000';

interface ClinicalNote {
  patient_info?: {
    chief_complaint?: string;
    history_present_illness?: string;
  };
  subjective?: {
    symptoms?: string[];
    duration?: string;
    severity?: string;
  };
  objective?: {
    vitals?: Record<string, string>;
    physical_exam?: string;
    imaging_findings?: string;
  };
  assessment?: {
    primary_diagnosis?: string;
    differential?: string[];
  };
  plan?: {
    medications?: string[];
    follow_up?: string;
    patient_education?: string;
  };
  flags?: string[];
  missing_info?: string[];
  error?: string;
}

interface AgentMessage {
  type: string;
  phase?: string;
  message?: string;
  goal?: string;
  progress?: string;
  action?: Record<string, unknown>;
  question?: string;
  field?: string;
  data?: string;
  status?: string;
}

export default function Dashboard() {
  // State
  const [transcript, setTranscript] = useState('');
  const [note, setNote] = useState<ClinicalNote | null>(null);
  const [loading, setLoading] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [agentActive, setAgentActive] = useState(false);
  const [agentStatus, setAgentStatus] = useState<AgentMessage | null>(null);
  const [screenshot, setScreenshot] = useState<string | null>(null);
  const [actionLog, setActionLog] = useState<string[]>([]);
  const [pendingQuestion, setPendingQuestion] = useState<{
    question: string;
    field: string;
  } | null>(null);
  const [useOpenEMR, setUseOpenEMR] = useState(false);

  // Refs
  const wsRef = useRef<WebSocket | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const imageInputRef = useRef<HTMLInputElement>(null);

  // Cleanup WebSocket on unmount
  useEffect(() => {
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, []);

  // Handle audio file upload and transcription
  const handleAudioUpload = useCallback(async (file: File) => {
    setLoading('Transcribing with Whisper Small...');
    setError(null);

    try {
      const formData = new FormData();
      formData.append('audio', file);

      const response = await fetch(`${API_BASE}/transcribe`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`Transcription failed: ${response.statusText}`);
      }

      const data = await response.json();
      setTranscript(data.transcript);
      setLoading(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Transcription failed');
      setLoading(null);
    }
  }, []);

  // Handle clinical analysis with MedGemma
  const handleAnalyze = useCallback(
    async (images: File[] = []) => {
      if (!transcript) {
        setError('No transcript to analyze');
        return;
      }

      setLoading('Analyzing with MedGemma 1.5 4B...');
      setError(null);

      try {
        const formData = new FormData();
        formData.append('transcript', transcript);
        images.forEach((img) => formData.append('images', img));

        const response = await fetch(`${API_BASE}/analyze`, {
          method: 'POST',
          body: formData,
        });

        if (!response.ok) {
          throw new Error(`Analysis failed: ${response.statusText}`);
        }

        const data = await response.json();
        setNote(data.note);
        setLoading(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Analysis failed');
        setLoading(null);
      }
    },
    [transcript]
  );

  // Start browser agent
  const startAgent = useCallback(
    (config: { patientId?: string; credentials?: { username: string; password: string } }) => {
      if (!note) {
        setError('No clinical note to inject');
        return;
      }

      setAgentActive(true);
      setActionLog([]);
      setError(null);

      const ws = new WebSocket('ws://localhost:8000/ws/agent');
      wsRef.current = ws;

      ws.onopen = () => {
        ws.send(
          JSON.stringify({
            type: 'start',
            patient_id: config.patientId,
            openemr_url: useOpenEMR ? 'http://localhost/openemr' : 'http://localhost:8000/mock-ehr/',
            credentials: config.credentials,
          })
        );
      };

      ws.onmessage = (event) => {
        const data: AgentMessage = JSON.parse(event.data);

        if (data.type === 'status') {
          setAgentStatus(data);
          if (data.action) {
            const action = data.action;
            setActionLog((prev) => [
              ...prev.slice(-19),
              `${action.action}: ${action.reason || JSON.stringify(action)}`,
            ]);
          }
        } else if (data.type === 'screenshot') {
          setScreenshot(`data:image/png;base64,${data.data}`);
        } else if (data.type === 'question') {
          setPendingQuestion({
            question: data.question || 'Please provide information',
            field: data.field || 'unknown',
          });
        } else if (data.type === 'complete' || data.type === 'error' || data.type === 'stopped') {
          setAgentActive(false);
          setAgentStatus(data);
        }
      };

      ws.onerror = (err) => {
        console.error('WebSocket error:', err);
        setError('WebSocket connection error');
        setAgentActive(false);
      };

      ws.onclose = () => {
        setAgentActive(false);
        wsRef.current = null;
      };
    },
    [note, useOpenEMR]
  );

  // Stop agent
  const stopAgent = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.send(JSON.stringify({ type: 'stop' }));
    }
  }, []);

  // Send user response to agent
  const handleUserResponse = useCallback((field: string, value: string) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'response', field, value }));
    }
    setPendingQuestion(null);
  }, []);

  // Cancel user question (stops agent)
  const handleCancelQuestion = useCallback(() => {
    stopAgent();
    setPendingQuestion(null);
  }, [stopAgent]);

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-50 to-gray-100">
      {/* Header */}
      <header className="bg-white shadow-sm border-b border-gray-200">
        <div className="max-w-7xl mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-2xl font-bold text-gray-900">EHR-Nav</h1>
              <p className="text-sm text-gray-500">
                MedGemma-powered Clinical Documentation Assistant
              </p>
            </div>
            <div className="flex items-center gap-4">
              <span
                className={`inline-flex items-center px-3 py-1 rounded-full text-sm ${
                  agentActive
                    ? 'bg-green-100 text-green-800'
                    : 'bg-gray-100 text-gray-600'
                }`}
              >
                <span
                  className={`w-2 h-2 rounded-full mr-2 ${
                    agentActive ? 'bg-green-500 animate-pulse' : 'bg-gray-400'
                  }`}
                />
                {agentActive ? 'Agent Active' : 'Agent Idle'}
              </span>
            </div>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 py-6">
        {/* Error Banner */}
        {error && (
          <div className="mb-6 p-4 bg-red-50 border border-red-200 rounded-lg">
            <div className="flex items-center justify-between">
              <p className="text-red-800">{error}</p>
              <button
                onClick={() => setError(null)}
                className="text-red-600 hover:text-red-800"
              >
                Dismiss
              </button>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Left Panel: Clinical Pipeline */}
          <div className="space-y-6">
            {/* Step 1: Audio Upload */}
            <section className="bg-white rounded-xl shadow-sm p-6 border border-gray-200">
              <h2 className="text-lg font-semibold text-gray-900 mb-4">
                1. Upload Consultation Audio
              </h2>
              <input
                ref={fileInputRef}
                type="file"
                accept="audio/*"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleAudioUpload(file);
                }}
                className="block w-full text-sm text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:text-sm file:font-medium file:bg-blue-50 file:text-blue-700 hover:file:bg-blue-100 cursor-pointer"
              />
              {transcript && (
                <div className="mt-4">
                  <h3 className="text-sm font-medium text-gray-700 mb-2">
                    Transcript:
                  </h3>
                  <div className="p-3 bg-gray-50 rounded-lg max-h-40 overflow-y-auto">
                    <p className="text-sm text-gray-700 whitespace-pre-wrap">
                      {transcript}
                    </p>
                  </div>
                </div>
              )}
            </section>

            {/* Step 2: Medical Images */}
            <section className="bg-white rounded-xl shadow-sm p-6 border border-gray-200">
              <h2 className="text-lg font-semibold text-gray-900 mb-4">
                2. Add Medical Images (Optional)
              </h2>
              <input
                ref={imageInputRef}
                type="file"
                accept="image/*"
                multiple
                onChange={(e) => {
                  const files = e.target.files;
                  if (files) handleAnalyze(Array.from(files));
                }}
                className="block w-full text-sm text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:text-sm file:font-medium file:bg-green-50 file:text-green-700 hover:file:bg-green-100 cursor-pointer"
                disabled={!transcript}
              />
              <button
                onClick={() => handleAnalyze([])}
                disabled={!transcript || loading !== null}
                className="mt-4 w-full py-3 px-4 bg-blue-600 text-white rounded-lg font-medium hover:bg-blue-700 disabled:bg-gray-300 disabled:cursor-not-allowed transition-colors"
              >
                Analyze with MedGemma
              </button>
            </section>

            {/* Step 3: Clinical Note */}
            {note && <ClinicalNoteCard note={note} />}

            {/* Step 4: EHR Injection */}
            {note && (
              <section className="bg-white rounded-xl shadow-sm p-6 border border-gray-200">
                <h2 className="text-lg font-semibold text-gray-900 mb-4">
                  4. Inject into EHR
                </h2>
                <div className="space-y-4">
                  {/* EHR Target Toggle */}
                  <div className="flex items-center gap-3 p-3 bg-gray-50 rounded-lg">
                    <span className={`text-sm font-medium ${!useOpenEMR ? 'text-blue-700' : 'text-gray-400'}`}>
                      Mock EHR
                    </span>
                    <button
                      onClick={() => setUseOpenEMR(!useOpenEMR)}
                      className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
                        useOpenEMR ? 'bg-green-600' : 'bg-gray-300'
                      }`}
                      disabled={agentActive}
                    >
                      <span
                        className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
                          useOpenEMR ? 'translate-x-6' : 'translate-x-1'
                        }`}
                      />
                    </button>
                    <span className={`text-sm font-medium ${useOpenEMR ? 'text-green-700' : 'text-gray-400'}`}>
                      OpenEMR
                    </span>
                    <span className="ml-auto text-xs text-gray-400">
                      {useOpenEMR ? 'localhost/openemr' : 'localhost:8000/mock-ehr'}
                    </span>
                  </div>
                  <div>
                    <label className="block text-sm font-medium text-gray-700 mb-1">
                      Patient ID (optional)
                    </label>
                    <input
                      type="text"
                      placeholder="Enter patient MRN..."
                      className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent"
                      id="patientId"
                    />
                  </div>
                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <label className="block text-sm font-medium text-gray-700 mb-1">
                        Username
                      </label>
                      <input
                        type="text"
                        defaultValue="admin"
                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent"
                        id="username"
                      />
                    </div>
                    <div>
                      <label className="block text-sm font-medium text-gray-700 mb-1">
                        Password
                      </label>
                      <input
                        type="password"
                        defaultValue="pass"
                        className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent"
                        id="password"
                      />
                    </div>
                  </div>
                  <button
                    onClick={() => {
                      const patientId = (
                        document.getElementById('patientId') as HTMLInputElement
                      )?.value;
                      const username = (
                        document.getElementById('username') as HTMLInputElement
                      )?.value;
                      const password = (
                        document.getElementById('password') as HTMLInputElement
                      )?.value;
                      startAgent({
                        patientId: patientId || undefined,
                        credentials:
                          username && password
                            ? { username, password }
                            : undefined,
                      });
                    }}
                    disabled={agentActive}
                    className="w-full py-3 px-4 bg-green-600 text-white rounded-lg font-medium hover:bg-green-700 disabled:bg-gray-300 disabled:cursor-not-allowed transition-colors"
                  >
                    {agentActive ? 'Agent Running...' : 'Start Browser Agent'}
                  </button>
                  {agentActive && (
                    <button
                      onClick={stopAgent}
                      className="w-full py-2 px-4 bg-red-100 text-red-700 rounded-lg font-medium hover:bg-red-200 transition-colors"
                    >
                      Stop Agent
                    </button>
                  )}
                </div>
              </section>
            )}
          </div>

          {/* Right Panel: Browser View & Agent Status */}
          <div className="space-y-6">
            <BrowserView
              screenshot={screenshot}
              agentActive={agentActive}
              agentStatus={agentStatus}
              actionLog={actionLog}
            />
            {agentStatus && <AgentStatusPanel status={agentStatus} />}
          </div>
        </div>
      </main>

      {/* Loading Overlay */}
      {loading && (
        <div className="loading-overlay">
          <div className="loading-card">
            <div className="spinner" />
            <p className="mt-4 text-gray-700">{loading}</p>
          </div>
        </div>
      )}

      {/* Missing Fields Dialog */}
      {pendingQuestion && (
        <MissingFieldsDialog
          question={pendingQuestion.question}
          field={pendingQuestion.field}
          onSubmit={(value) => handleUserResponse(pendingQuestion.field, value)}
          onCancel={handleCancelQuestion}
        />
      )}
    </div>
  );
}
