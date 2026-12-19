// Risk tier badge component

import React from 'react';

type RiskTier = 'benign_appearing' | 'dermatologist_review' | 'inconclusive';

interface RiskBadgeProps {
  tier: RiskTier;
  label: string;
  className?: string;
}

const TIER_STYLES: Record<RiskTier, { bg: string; border: string; text: string; icon: React.ReactNode }> = {
  benign_appearing: {
    bg: 'bg-benign/10',
    border: 'border-benign/30',
    text: 'text-benign',
    icon: (
      <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="2">
        <path strokeLinecap="round" strokeLinejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 0112 5.25c-3.426 0-6.481 1.328-8.768 3.632m8.768 7.25a15.925 15.925 0 01-4.803 1.485" />
      </svg>
    ),
  },
  dermatologist_review: {
    bg: 'bg-review/10',
    border: 'border-review/30',
    text: 'text-review',
    icon: (
      <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="2">
        <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m9-.75a9 9 0 11-18 0 9 9 0 0118 0zm-9 3.75h.008v.008H12v-.008z" />
      </svg>
    ),
  },
  inconclusive: {
    bg: 'bg-white/5',
    border: 'border-hairline',
    text: 'text-muted',
    icon: (
      <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth="2">
        <path strokeLinecap="round" strokeLinejoin="round" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
      </svg>
    ),
  },
};

export function RiskBadge({ tier, label, className }: RiskBadgeProps) {
  const style = TIER_STYLES[tier];

  return (
    <span className={`
      inline-flex items-center gap-2 glass rounded-full px-4 py-2 text-sm font-medium
      ${style.bg} ${style.border} ${style.text} ${className || ''}
    `}>
      {style.icon}
      {label}
    </span>
  );
}