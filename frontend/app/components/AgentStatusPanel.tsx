'use client';

interface AgentMessage {
  type: string;
  phase?: string;
  message?: string;
  goal?: string;
  progress?: string;
  action?: Record<string, unknown>;
  status?: string;
  goals_attempted?: number;
  total_actions?: number;
}

interface Props {
  status: AgentMessage;
}

const phaseColors: Record<string, string> = {
  idle: 'bg-gray-100 text-gray-800',
  starting: 'bg-yellow-100 text-yellow-800',
  navigating: 'bg-blue-100 text-blue-800',
  ready: 'bg-green-100 text-green-800',
  working: 'bg-blue-100 text-blue-800',
  acting: 'bg-purple-100 text-purple-800',
  waiting_for_user: 'bg-orange-100 text-orange-800',
  complete: 'bg-green-100 text-green-800',
  error: 'bg-red-100 text-red-800',
  stopped: 'bg-gray-100 text-gray-800',
};

const phaseIcons: Record<string, JSX.Element> = {
  idle: (
    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
    </svg>
  ),
  starting: (
    <svg className="w-4 h-4 animate-spin" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15" />
    </svg>
  ),
  working: (
    <svg className="w-4 h-4 animate-pulse" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
    </svg>
  ),
  acting: (
    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 15l-2 5L9 9l11 4-5 2zm0 0l5 5M7.188 2.239l.777 2.897M5.136 7.965l-2.898-.777M13.95 4.05l-2.122 2.122m-5.657 5.656l-2.12 2.122" />
    </svg>
  ),
  waiting_for_user: (
    <svg className="w-4 h-4 animate-bounce" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8.228 9c.549-1.165 2.03-2 3.772-2 2.21 0 4 1.343 4 3 0 1.4-1.278 2.575-3.006 2.907-.542.104-.994.54-.994 1.093m0 3h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
    </svg>
  ),
  complete: (
    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
    </svg>
  ),
  error: (
    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
    </svg>
  ),
};

export default function AgentStatusPanel({ status }: Props) {
  const phase = status.phase || status.type || 'idle';
  const colorClass = phaseColors[phase] || phaseColors.idle;
  const icon = phaseIcons[phase] || phaseIcons.idle;

  return (
    <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-4">
      <h3 className="text-sm font-semibold text-gray-700 mb-3">Agent Status</h3>

      {/* Phase Badge */}
      <div className="flex items-center gap-2 mb-4">
        <span className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-sm font-medium ${colorClass}`}>
          {icon}
          {phase.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())}
        </span>
        {status.progress && (
          <span className="text-sm text-gray-500">{status.progress}</span>
        )}
      </div>

      {/* Message */}
      {status.message && (
        <div className="mb-4">
          <p className="text-sm text-gray-600">{status.message}</p>
        </div>
      )}

      {/* Goal */}
      {status.goal && (
        <div className="mb-4">
          <p className="text-xs font-medium text-gray-500 uppercase tracking-wide mb-1">
            Current Goal
          </p>
          <p className="text-sm text-gray-800">{status.goal}</p>
        </div>
      )}

      {/* Current Action */}
      {status.action && (
        <div className="mb-4">
          <p className="text-xs font-medium text-gray-500 uppercase tracking-wide mb-1">
            Current Action
          </p>
          <div className="bg-gray-50 rounded p-2">
            <code className="text-xs text-gray-700">
              {JSON.stringify(status.action, null, 2)}
            </code>
          </div>
        </div>
      )}

      {/* Completion Stats */}
      {status.type === 'complete' && (
        <div className="grid grid-cols-2 gap-4 mt-4 pt-4 border-t border-gray-200">
          {status.goals_attempted !== undefined && (
            <div className="text-center">
              <p className="text-2xl font-bold text-green-600">
                {status.goals_attempted}
              </p>
              <p className="text-xs text-gray-500">Goals Attempted</p>
            </div>
          )}
          {status.total_actions !== undefined && (
            <div className="text-center">
              <p className="text-2xl font-bold text-blue-600">
                {status.total_actions}
              </p>
              <p className="text-xs text-gray-500">Total Actions</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
