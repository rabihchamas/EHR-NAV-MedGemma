'use client';

interface AgentMessage {
  type: string;
  phase?: string;
  message?: string;
  goal?: string;
  progress?: string;
  action?: Record<string, unknown>;
}

interface Props {
  screenshot: string | null;
  agentActive: boolean;
  agentStatus: AgentMessage | null;
  actionLog: string[];
}

export default function BrowserView({
  screenshot,
  agentActive,
  agentStatus,
  actionLog,
}: Props) {
  return (
    <div className="bg-white rounded-xl shadow-sm border border-gray-200 overflow-hidden">
      {/* Browser Chrome */}
      <div className="browser-toolbar">
        <div className="flex gap-1.5">
          <div className="browser-dot bg-red-500" />
          <div className="browser-dot bg-yellow-500" />
          <div className="browser-dot bg-green-500" />
        </div>
        <div className="flex-1 ml-4">
          <div className="bg-gray-700 rounded px-3 py-1 text-sm text-gray-300 font-mono truncate">
            {agentStatus?.type === 'status'
              ? agentStatus.message || 'OpenEMR Browser Agent'
              : 'OpenEMR Browser Agent'}
          </div>
        </div>
        {agentActive && (
          <span className="flex items-center text-green-400 text-xs">
            <span className="w-2 h-2 bg-green-400 rounded-full mr-2 animate-pulse" />
            Active
          </span>
        )}
      </div>

      {/* Browser Content */}
      <div className="relative bg-gray-900 h-[400px] flex items-center justify-center overflow-hidden">
        {screenshot ? (
          <img
            src={screenshot}
            alt="Browser Screenshot"
            className="max-w-full max-h-full object-contain"
          />
        ) : (
          <div className="text-center text-gray-500">
            <svg
              className="w-16 h-16 mx-auto mb-4 text-gray-600"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={1.5}
                d="M9.75 17L9 20l-1 1h8l-1-1-.75-3M3 13h18M5 17h14a2 2 0 002-2V5a2 2 0 00-2-2H5a2 2 0 00-2 2v10a2 2 0 002 2z"
              />
            </svg>
            <p className="text-sm">Browser view will appear here</p>
            <p className="text-xs text-gray-600 mt-1">
              Start the agent to see live browser automation
            </p>
          </div>
        )}

        {/* Status Overlay */}
        {agentActive && agentStatus?.goal && (
          <div className="absolute top-4 left-4 right-4">
            <div className="bg-black/70 backdrop-blur-sm rounded-lg px-4 py-2">
              <div className="flex items-center justify-between text-white text-sm">
                <span className="font-medium">{agentStatus.goal}</span>
                {agentStatus.progress && (
                  <span className="text-green-400 text-xs">
                    {agentStatus.progress}
                  </span>
                )}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Action Log */}
      <div className="bg-gray-50 border-t border-gray-200 p-4 max-h-48 overflow-y-auto">
        <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-2">
          Action Log
        </h4>
        {actionLog.length > 0 ? (
          <div className="space-y-1">
            {actionLog.map((action, i) => (
              <div
                key={i}
                className="action-log-item flex items-start gap-2"
              >
                <span className="text-green-500 select-none">{'>'}</span>
                <span className="text-gray-600 break-all">{action}</span>
              </div>
            ))}
          </div>
        ) : (
          <p className="text-xs text-gray-400 italic">
            No actions yet. Start the agent to see activity.
          </p>
        )}
      </div>
    </div>
  );
}
