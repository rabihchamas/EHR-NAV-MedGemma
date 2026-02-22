'use client';

import { useState } from 'react';

interface ClinicalNote {
  patient_info?: {
    chief_complaint?: string;
    history_present_illness?: string;
  };
  subjective?: {
    symptoms?: string[];
    duration?: string;
    severity?: string;
    associated_factors?: string;
  };
  objective?: {
    vitals?: Record<string, string>;
    physical_exam?: string;
    imaging_findings?: string;
  };
  assessment?: {
    primary_diagnosis?: string;
    differential?: string[];
    clinical_reasoning?: string;
  };
  plan?: {
    medications?: string[];
    procedures?: string[];
    follow_up?: string;
    patient_education?: string;
    referrals?: string[];
  };
  flags?: string[];
  missing_info?: string[];
  error?: string;
}

interface Props {
  note: ClinicalNote;
}

export default function ClinicalNoteCard({ note }: Props) {
  const [expanded, setExpanded] = useState(false);

  if (note.error) {
    return (
      <section className="bg-white rounded-xl shadow-sm p-6 border border-red-200">
        <h2 className="text-lg font-semibold text-red-700 mb-2">
          Analysis Error
        </h2>
        <p className="text-red-600">{note.error}</p>
      </section>
    );
  }

  return (
    <section className="bg-white rounded-xl shadow-sm border border-gray-200 overflow-hidden">
      <div className="p-6">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-lg font-semibold text-gray-900">
            3. Generated Clinical Note
          </h2>
          <button
            onClick={() => setExpanded(!expanded)}
            className="text-sm text-blue-600 hover:text-blue-800"
          >
            {expanded ? 'Collapse' : 'Expand'}
          </button>
        </div>

        {/* Flags/Alerts */}
        {note.flags && note.flags.length > 0 && (
          <div className="clinical-flag rounded-lg mb-4">
            <p className="text-sm font-semibold text-red-800 mb-1">
              Alerts & Flags
            </p>
            <ul className="text-sm text-red-700 space-y-1">
              {note.flags.map((flag, i) => (
                <li key={i} className="flex items-start gap-2">
                  <span className="text-red-500 mt-0.5">!</span>
                  {flag}
                </li>
              ))}
            </ul>
          </div>
        )}

        {/* Chief Complaint */}
        {note.patient_info?.chief_complaint && (
          <div className="clinical-section">
            <p className="clinical-section-title">Chief Complaint</p>
            <p className="text-gray-800">{note.patient_info.chief_complaint}</p>
          </div>
        )}

        {/* Assessment Summary */}
        {note.assessment?.primary_diagnosis && (
          <div className="clinical-section">
            <p className="clinical-section-title">Assessment</p>
            <p className="text-gray-800 font-medium">
              {note.assessment.primary_diagnosis}
            </p>
            {note.assessment.differential && note.assessment.differential.length > 0 && (
              <p className="text-sm text-gray-600 mt-1">
                DDx: {note.assessment.differential.join(', ')}
              </p>
            )}
          </div>
        )}

        {/* Expanded Details */}
        {expanded && (
          <>
            {/* HPI */}
            {note.patient_info?.history_present_illness && (
              <div className="clinical-section">
                <p className="clinical-section-title">History of Present Illness</p>
                <p className="text-gray-700 text-sm">
                  {note.patient_info.history_present_illness}
                </p>
              </div>
            )}

            {/* Subjective */}
            {note.subjective && (
              <div className="clinical-section">
                <p className="clinical-section-title">Subjective</p>
                <div className="text-sm text-gray-700 space-y-1">
                  {note.subjective.symptoms && note.subjective.symptoms.length > 0 && (
                    <p>
                      <span className="font-medium">Symptoms:</span>{' '}
                      {note.subjective.symptoms.join(', ')}
                    </p>
                  )}
                  {note.subjective.duration && (
                    <p>
                      <span className="font-medium">Duration:</span>{' '}
                      {note.subjective.duration}
                    </p>
                  )}
                  {note.subjective.severity && (
                    <p>
                      <span className="font-medium">Severity:</span>{' '}
                      {note.subjective.severity}
                    </p>
                  )}
                </div>
              </div>
            )}

            {/* Objective */}
            {note.objective && (
              <div className="clinical-section">
                <p className="clinical-section-title">Objective</p>
                <div className="text-sm text-gray-700 space-y-2">
                  {/* Vitals */}
                  {note.objective.vitals && Object.keys(note.objective.vitals).length > 0 && (
                    <div>
                      <span className="font-medium">Vitals: </span>
                      {Object.entries(note.objective.vitals)
                        .filter(([_, v]) => v)
                        .map(([k, v]) => `${k.toUpperCase()}: ${v}`)
                        .join(', ')}
                    </div>
                  )}
                  {note.objective.physical_exam && (
                    <p>
                      <span className="font-medium">Physical Exam:</span>{' '}
                      {note.objective.physical_exam}
                    </p>
                  )}
                  {note.objective.imaging_findings && (
                    <p>
                      <span className="font-medium">Imaging:</span>{' '}
                      {note.objective.imaging_findings}
                    </p>
                  )}
                </div>
              </div>
            )}

            {/* Plan */}
            {note.plan && (
              <div className="clinical-section">
                <p className="clinical-section-title">Plan</p>
                <div className="text-sm text-gray-700 space-y-1">
                  {note.plan.medications && note.plan.medications.length > 0 && (
                    <p>
                      <span className="font-medium">Medications:</span>{' '}
                      {note.plan.medications.join(', ')}
                    </p>
                  )}
                  {note.plan.procedures && note.plan.procedures.length > 0 && (
                    <p>
                      <span className="font-medium">Procedures:</span>{' '}
                      {note.plan.procedures.join(', ')}
                    </p>
                  )}
                  {note.plan.follow_up && (
                    <p>
                      <span className="font-medium">Follow-up:</span>{' '}
                      {note.plan.follow_up}
                    </p>
                  )}
                  {note.plan.patient_education && (
                    <p>
                      <span className="font-medium">Instructions:</span>{' '}
                      {note.plan.patient_education}
                    </p>
                  )}
                  {note.plan.referrals && note.plan.referrals.length > 0 && (
                    <p>
                      <span className="font-medium">Referrals:</span>{' '}
                      {note.plan.referrals.join(', ')}
                    </p>
                  )}
                </div>
              </div>
            )}

            {/* Missing Info */}
            {note.missing_info && note.missing_info.length > 0 && (
              <div className="clinical-section bg-yellow-50 border-yellow-200">
                <p className="clinical-section-title text-yellow-800">
                  Information to Collect
                </p>
                <ul className="text-sm text-yellow-700 space-y-1">
                  {note.missing_info.map((item, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <span className="text-yellow-600">-</span>
                      {item}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </>
        )}

        {/* Quick Summary when collapsed */}
        {!expanded && note.plan?.follow_up && (
          <div className="clinical-section">
            <p className="clinical-section-title">Plan Summary</p>
            <p className="text-sm text-gray-700">
              {note.plan.medications && note.plan.medications.length > 0 && (
                <span>Rx: {note.plan.medications.join(', ')}. </span>
              )}
              {note.plan.follow_up && <span>F/U: {note.plan.follow_up}</span>}
            </p>
          </div>
        )}
      </div>

      {/* JSON View Toggle */}
      <details className="border-t border-gray-200">
        <summary className="px-6 py-3 text-sm text-gray-500 cursor-pointer hover:bg-gray-50">
          View Raw JSON
        </summary>
        <pre className="px-6 py-4 bg-gray-50 text-xs overflow-x-auto max-h-64">
          {JSON.stringify(note, null, 2)}
        </pre>
      </details>
    </section>
  );
}
