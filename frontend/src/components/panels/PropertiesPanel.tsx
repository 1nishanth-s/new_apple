import React, { useState } from 'react';
import {
  Brain,
  CheckCircle2,
  ExternalLink,
  Info,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Store,
  X,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { WorkflowNodeData } from '../../types';

interface PropertiesPanelProps {
  nodeData: WorkflowNodeData | null;
  onClose: () => void;
  onReplaceComponent: (category: string, newComponentId: string) => Promise<void>;
  isReplacing?: boolean;
}

export const PropertiesPanel: React.FC<PropertiesPanelProps> = ({
  nodeData,
  onClose,
  onReplaceComponent,
  isReplacing = false,
}) => {
  const [showAlternatives, setShowAlternatives] = useState(false);

  if (!nodeData) {
    return (
      <div className="w-80 border-l border-[#DECDB3] bg-[#FFFDF8] p-6 flex flex-col items-center justify-center text-center text-[#635D50] select-none shrink-0">
        <Info size={30} className="text-[#C4A574] mb-3" />
        <p className="text-xs font-medium">
          Select any node on the canvas to inspect hardware specifications and alternatives.
        </p>
      </div>
    );
  }

  const isComponent = nodeData.kind === 'component' || nodeData.kind === 'existing';
  const isRetained = nodeData.status === 'reusable' || nodeData.upgrade_role === 'retained';

  return (
    <aside className="w-84 md:w-96 border-l border-[#DECDB3] bg-[#FFFDF8] flex flex-col h-full overflow-hidden select-none z-10 animate-fadeIn shrink-0 shadow-[-4px_0_16px_rgba(43,41,35,0.04)]">
      {/* Header */}
      <div className="p-4 border-b border-[#DECDB3] flex items-center justify-between bg-[#F8F1E5]">
        <div className="min-w-0">
          <span className="text-[10px] uppercase font-mono tracking-wider text-[#B34230] font-bold">
            {isComponent ? `${nodeData.category} details` : `${nodeData.kind} analysis`}
          </span>
          <h2 className="text-sm font-display font-bold text-[#2B2923] truncate" title={nodeData.label}>
            {nodeData.label}
          </h2>
          {nodeData.subtitle && (
            <div className="text-xs text-[#635D50] truncate">{nodeData.subtitle}</div>
          )}
          {nodeData.upgrade_role && (
            <div className="mt-1.5 flex items-center gap-1.5">
              <span
                className={`text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full border ${
                  nodeData.upgrade_role === 'primary'
                    ? 'bg-[#B34230] text-[#FFFDF8] border-[#B34230]'
                    : nodeData.upgrade_role === 'dependency'
                    ? 'bg-[#2B2923] text-[#FFFDF8] border-[#2B2923]'
                    : nodeData.upgrade_role === 'retained'
                    ? 'bg-[#E6D5B8] text-[#635D50] border-[#DECDB3]'
                    : 'bg-[#B34230]/15 text-[#B34230] border-[#B34230]/40'
                }`}
              >
                {nodeData.upgrade_role === 'primary'
                  ? 'Primary Upgrade'
                  : nodeData.upgrade_role === 'dependency'
                  ? 'Required Dependency'
                  : nodeData.upgrade_role === 'retained'
                  ? 'Retained Component'
                  : 'Unresolved Incompatibility'}
              </span>
            </div>
          )}
        </div>
        <button
          onClick={onClose}
          className="p-1.5 rounded-lg text-[#635D50] hover:text-[#B34230] hover:bg-[#E6D5B8]/60 transition"
          aria-label="Close inspector"
        >
          <X size={16} />
        </button>
      </div>

      {/* Body scrollable */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {/* Required Dependency Reason */}
        {nodeData.dependency_reason && (
          <div className="rounded-xl border border-[#C49650] bg-[#FDF6EB] p-3.5 space-y-1.5">
            <div className="text-[10px] uppercase font-mono tracking-wider text-[#9D6122] font-bold flex items-center gap-1.5">
              <ShieldAlert size={12} className="text-[#9D6122]" /> Required Dependency Reason
            </div>
            <p className="text-xs text-[#5E411C] leading-relaxed font-medium">
              {nodeData.dependency_reason}
            </p>
          </div>
        )}

        {/* Existing Baseline Hardware */}
        {nodeData.baseline_name && (
          <div className="rounded-xl border border-[#DECDB3] bg-[#F8F1E5] p-3 text-xs flex items-center justify-between">
            <span className="text-[10px] uppercase font-mono tracking-wider text-[#635D50] font-semibold">
              Current Installed
            </span>
            <span className="font-semibold text-[#2B2923] truncate ml-2">
              {nodeData.baseline_name}
            </span>
          </div>
        )}

        {/* Price Card */}
        {typeof nodeData.price === 'number' && (
          <div className="rounded-xl border border-[#DECDB3] bg-[#F8F1E5] p-3.5 flex items-center justify-between">
            <div>
              <div className="text-[10px] uppercase tracking-wider text-[#635D50] font-mono font-semibold">
                {isRetained ? 'Retained Cost' : 'Recorded INR Price'}
              </div>
              <div className="text-xl font-bold font-mono text-[#3F6A4B] mt-0.5">
                {isRetained ? '₹0 (Installed)' : `₹${nodeData.price.toLocaleString()}`}
              </div>
            </div>
            {nodeData.seller && (
              <div className="text-right">
                <div className="text-[10px] text-[#635D50]">Retailer</div>
                <div className="text-xs font-semibold text-[#2B2923] flex items-center gap-1 justify-end">
                  <Store size={12} className="text-[#B34230]" />
                  {nodeData.seller}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Source, Lifecycle & Market Availability */}
        {(nodeData.priceBasis || nodeData.lifecycleStatus || nodeData.indianMarketStatus) && (
          <div className="text-[11px] text-[#635D50] bg-[#F8F1E5] rounded-xl p-3 border border-[#DECDB3] space-y-1.5">
            {nodeData.priceBasis && (
              <div className="flex items-center justify-between">
                <span className="text-[#635D50]">Price Basis:</span>
                <span className="text-[#2B2923] font-semibold">{nodeData.priceBasis}</span>
              </div>
            )}
            {nodeData.lifecycleStatus && (
              <div className="flex items-center justify-between">
                <span className="text-[#635D50]">Product Lifecycle:</span>
                <span
                  className={`font-semibold ${
                    nodeData.lifecycleStatus === 'ACTIVE'
                      ? 'text-[#3F6A4B]'
                      : nodeData.lifecycleStatus === 'DISCONTINUED'
                      ? 'text-[#9D6122]'
                      : 'text-[#2B2923]'
                  }`}
                >
                  {nodeData.lifecycleStatus}
                </span>
              </div>
            )}
            {nodeData.indianMarketStatus && (
              <div className="flex items-center justify-between">
                <span className="text-[#635D50]">Indian Market Evidence:</span>
                <span
                  className={`font-semibold ${
                    nodeData.indianMarketStatus === 'VERIFIED_INDIAN_LISTING'
                      ? 'text-[#3F6A4B]'
                      : 'text-[#9D6122]'
                  }`}
                >
                  {nodeData.indianMarketStatus.replace(/_/g, ' ')}
                </span>
              </div>
            )}
            {nodeData.availability && (
              <div className="flex items-center justify-between">
                <span className="text-[#635D50]">Stock Availability:</span>
                <span
                  className={`capitalize font-semibold ${
                    nodeData.availability === 'available' || nodeData.availability === 'installed'
                      ? 'text-[#3F6A4B]'
                      : nodeData.availability === 'unavailable'
                      ? 'text-[#B34230]'
                      : 'text-[#2B2923]'
                  }`}
                >
                  {nodeData.availability}
                </span>
              </div>
            )}
            {nodeData.sourceUrl && (
              <div className="pt-1 border-t border-[#DECDB3]/70">
                <a
                  href={nodeData.sourceUrl}
                  target="_blank"
                  rel="noreferrer"
                  className="text-[#B34230] hover:underline font-medium flex items-center gap-1 text-[10.5px]"
                >
                  <ExternalLink size={10} /> View verified store listing
                </a>
              </div>
            )}
          </div>
        )}

        {/* Market Status Warning */}
        {nodeData.marketStatusWarning && (
          <div className="rounded-xl border border-[#C49650] bg-[#FDF6EB] p-3 space-y-1">
            <div className="text-[10px] uppercase font-mono tracking-wider text-[#9D6122] font-bold flex items-center gap-1.5">
              <ShieldAlert size={12} className="text-[#9D6122]" /> Market & Availability Notice
            </div>
            <p className="text-[11px] text-[#5E411C] leading-relaxed">
              {nodeData.marketStatusWarning}
            </p>
          </div>
        )}

        {/* Supervised ML Performance Prediction */}
        {nodeData.mlPrediction && (
          <div className="rounded-xl border border-[#B34230]/35 bg-[#F8F1E5] p-3.5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[10px] uppercase font-mono tracking-wider text-[#B34230] font-bold flex items-center gap-1.5">
                <Sparkles size={12} className="text-[#B34230]" /> Supervised ML Estimate
              </span>
              <span
                className="text-[10px] px-2 py-0.5 rounded bg-[#FFFDF8] border border-[#DECDB3] text-[#2B2923] font-mono truncate max-w-[140px]"
                title={nodeData.mlPrediction.model || 'Ridge Model'}
              >
                {nodeData.mlPrediction.model || 'Ridge Model'}
              </span>
            </div>

            {nodeData.mlPrediction.reliabilityStatus && (
              <div className="space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[10px] uppercase font-mono tracking-wider text-[#635D50] font-semibold">
                    Coverage Status
                  </span>
                  <span
                    title={
                      nodeData.mlPrediction.reliabilityStatus === 'LIMITED EVIDENCE'
                        ? 'Component specs lie near the tail of training examples or an uncommon category; prediction remains valid.'
                        : undefined
                    }
                    className={`text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full border ${
                      nodeData.mlPrediction.reliabilityStatus === 'SUPPORTED'
                        ? 'bg-[#3F6A4B]/12 text-[#3F6A4B] border-[#3F6A4B]/35'
                        : nodeData.mlPrediction.reliabilityStatus === 'LIMITED EVIDENCE'
                        ? 'bg-[#C49650]/20 text-[#8D521B] border-[#C49650]/50'
                        : nodeData.mlPrediction.reliabilityStatus === 'OUTSIDE TRAINING RANGE'
                        ? 'bg-[#B34230]/12 text-[#B34230] border-[#B34230]/35'
                        : 'bg-[#E6D5B8] text-[#635D50] border-[#DECDB3]'
                    }`}
                  >
                    {nodeData.mlPrediction.reliabilityStatus}
                  </span>
                </div>
                {nodeData.mlPrediction.reliabilityStatus === 'SUPPORTED' && (
                  <p className="text-[10px] text-[#3F6A4B] leading-snug">
                    All specs sit within the central 5th–95th percentile training range with ≥ 5 category samples.
                  </p>
                )}
                {nodeData.mlPrediction.reliabilityStatus === 'LIMITED EVIDENCE' && (
                  <p className="text-[10px] text-[#635D50] leading-snug">
                    Specs stay within observed min–max training bounds, though one or more features sit outside the 5th–95th percentile tail, have sparse (&lt; 5) category support, or required imputation. Hardware compatibility is unaffected.
                  </p>
                )}
                {nodeData.mlPrediction.reliabilityStatus === 'OUTSIDE TRAINING RANGE' && (
                  <p className="text-[10px] text-[#8E3526] leading-snug">
                    One or more specs exceed observed min–max training bounds or use an unseen category; estimate relies on extrapolation with higher error risk (does not indicate hardware incompatibility).
                  </p>
                )}
              </div>
            )}

            {nodeData.mlPrediction.status === 'success' && nodeData.mlPrediction.score ? (
              <div>
                <div className="text-lg font-bold font-mono text-[#B34230]">
                  {nodeData.mlPrediction.score.toLocaleString()} pts
                </div>
                <div className="text-[11px] text-[#2B2923] font-medium">
                  {nodeData.mlPrediction.metric}
                </div>
                {typeof nodeData.mlPrediction.performanceIndex === 'number' && (
                  <div
                    className="text-[11px] font-mono font-semibold text-[#3F6A4B] mt-1"
                    title={`Relative 0–100 CPU/GPU index (${
                      nodeData.mlPrediction.normalizationVersion || 'p05-p95'
                    }), not a measured FPS or real-world percentage.`}
                  >
                    Relative Performance Index: {nodeData.mlPrediction.performanceIndex.toFixed(1)} / 100
                  </div>
                )}
                {nodeData.mlPrediction.errorRange &&
                  (nodeData.mlPrediction.errorRange.oof_mae ??
                    nodeData.mlPrediction.errorRange.cv_mae) && (
                    <div className="text-[10px] text-[#635D50] mt-1 font-mono">
                      Empirical OOF MAE: ±
                      {(
                        nodeData.mlPrediction.errorRange.oof_mae ??
                        nodeData.mlPrediction.errorRange.cv_mae
                      )?.toLocaleString()}{' '}
                      pts
                      {nodeData.mlPrediction.errorRange.oof_p80_abs_error
                        ? ` (80th pct: ±${nodeData.mlPrediction.errorRange.oof_p80_abs_error.toLocaleString()} pts)`
                        : ''}
                    </div>
                  )}
              </div>
            ) : (
              <div className="text-xs text-[#9D6122]">
                {nodeData.mlPrediction.reason || 'Estimate unavailable for this configuration'}
              </div>
            )}

            {nodeData.mlPrediction.coverageWarnings &&
              nodeData.mlPrediction.coverageWarnings.length > 0 && (
                <div
                  className={`rounded-lg border p-2 space-y-1 ${
                    nodeData.mlPrediction.reliabilityStatus === 'OUTSIDE TRAINING RANGE'
                      ? 'border-[#B34230]/45 bg-[#FDF2F0]'
                      : 'border-[#C49650] bg-[#FDF6EB]'
                  }`}
                >
                  {nodeData.mlPrediction.coverageWarnings.map((warn, idx) => (
                    <div
                      key={idx}
                      className={`text-[10px] leading-snug ${
                        nodeData.mlPrediction?.reliabilityStatus === 'OUTSIDE TRAINING RANGE'
                          ? 'text-[#7D291C]'
                          : 'text-[#5E411C]'
                      }`}
                    >
                      • {warn}
                    </div>
                  ))}
                </div>
              )}

            {nodeData.mlPrediction.influentialFeatures &&
              nodeData.mlPrediction.influentialFeatures.length > 0 && (
                <div className="pt-2 border-t border-[#DECDB3] space-y-1.5">
                  <div className="text-[10px] uppercase font-mono tracking-wider text-[#635D50] font-semibold">
                    Top Model Drivers (Correlated Specs)
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {nodeData.mlPrediction.influentialFeatures.map((feat) => (
                      <span
                        key={feat.feature}
                        className="text-[10px] font-mono px-2 py-0.5 rounded bg-[#FFFDF8] border border-[#DECDB3] text-[#2B2923]"
                        title={`OOF permutation R² drop: ${feat.oof_perm_r2_drop_mean.toFixed(3)}`}
                      >
                        {feat.feature.replace(/_/g, ' ')}
                      </span>
                    ))}
                  </div>
                </div>
              )}
          </div>
        )}

        {/* Recorded Empirical Benchmark */}
        {nodeData.empiricalBenchmark && (
          <div className="rounded-xl border border-[#3F6A4B]/35 bg-[#F2F7F3] p-3.5 space-y-1">
            <div className="text-[10px] uppercase font-mono tracking-wider text-[#3F6A4B] font-bold flex items-center gap-1.5">
              <CheckCircle2 size={12} /> Recorded Empirical Benchmark
            </div>
            <div className="text-lg font-bold font-mono text-[#3F6A4B]">
              {nodeData.empiricalBenchmark.score.toLocaleString()} pts
            </div>
            <div className="text-[11px] text-[#635D50]">
              {nodeData.empiricalBenchmark.metric} · {nodeData.empiricalBenchmark.source}
            </div>
          </div>
        )}

        {/* AI Selection Reasoning */}
        {nodeData.reason && (
          <div className="rounded-xl border border-[#DECDB3] bg-[#F8F1E5] p-3">
            <div className="text-[10px] uppercase font-mono tracking-wider text-[#635D50] font-bold mb-1 flex items-center gap-1">
              <Brain size={12} className="text-[#B34230]" /> Recommender Reasoning
            </div>
            <p className="text-xs text-[#2B2923] leading-relaxed">{nodeData.reason}</p>
          </div>
        )}

        {/* Detailed Hardware Specifications */}
        {nodeData.specs && Object.keys(nodeData.specs).length > 0 && (
          <div className="space-y-2">
            <div className="text-[10px] uppercase font-mono tracking-wider text-[#635D50] font-bold">
              Hardware Specifications
            </div>
            <div className="rounded-xl border border-[#DECDB3] bg-[#F8F1E5] divide-y divide-[#DECDB3]">
              {Object.entries(nodeData.specs).map(([key, val]) => (
                <div key={key} className="px-3 py-2 flex items-center justify-between text-xs">
                  <span className="text-[#635D50] capitalize">{key.replace(/_/g, ' ')}</span>
                  <span className="font-mono font-medium text-[#2B2923] truncate ml-2 max-w-[55%] text-right">
                    {String(val)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Validation Checks */}
        {nodeData.checks && nodeData.checks.length > 0 && (
          <div className="space-y-2">
            <div className="text-[10px] uppercase font-mono tracking-wider text-[#635D50] font-bold flex items-center gap-1.5">
              <ShieldCheck size={12} className="text-[#3F6A4B]" /> Compatibility Findings ({nodeData.checks.length})
            </div>
            <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
              {nodeData.checks.map((chk, idx) => (
                <div
                  key={idx}
                  className={`p-2.5 rounded-lg border text-[11px] ${
                    chk.status === 'compatible'
                      ? 'border-[#3F6A4B]/35 bg-[#F2F7F3] text-[#26422E]'
                      : chk.status === 'incompatible'
                      ? 'border-[#B34230]/40 bg-[#FDF3F1] text-[#6E2218]'
                      : 'border-[#DECDB3] bg-[#F8F1E5] text-[#2B2923]'
                  }`}
                >
                  <div className="font-semibold flex items-center justify-between mb-0.5">
                    <span>{chk.pair}</span>
                    <span className="capitalize text-[10px] font-mono px-1.5 py-0.5 rounded bg-[#FFFDF8] border border-current/20">
                      {chk.status}
                    </span>
                  </div>
                  <p className="text-[10px] text-[#635D50] leading-tight">{chk.reason}</p>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Alternative Component Choices */}
        {isComponent && nodeData.alternatives && nodeData.alternatives.length > 0 && (
          <div className="space-y-2 pt-2 border-t border-[#DECDB3]">
            <button
              onClick={() => setShowAlternatives(!showAlternatives)}
              className="w-full flex items-center justify-between px-3 py-2.5 rounded-xl bg-[#F8F1E5] border border-[#DECDB3] hover:border-[#B34230] text-xs font-semibold text-[#2B2923] transition"
            >
              <span className="flex items-center gap-2">
                <RefreshCw size={13} className="text-[#B34230]" />
                Compatible Alternatives ({nodeData.alternatives.length})
              </span>
              {showAlternatives ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
            </button>

            {showAlternatives && (
              <div className="space-y-2 animate-fadeIn">
                <p className="text-[11px] text-[#635D50]">
                  Select an alternative candidate. Compatibility and budget will be dynamically re-evaluated:
                </p>
                {nodeData.alternatives.map((alt) => (
                  <div
                    key={alt.id}
                    className="p-3 rounded-xl border border-[#DECDB3] hover:border-[#B34230] bg-[#FFFDF8] transition flex flex-col gap-2 shadow-sm"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="text-xs font-bold text-[#2B2923] truncate">{alt.name}</div>
                        <div className="text-[10px] text-[#635D50]">{alt.brand}</div>
                      </div>
                      <div className="text-xs font-bold font-mono text-[#3F6A4B] shrink-0">
                        {alt.price ? `₹${alt.price.toLocaleString()}` : 'Price unlisted'}
                      </div>
                    </div>

                    <button
                      disabled={isReplacing}
                      onClick={() => onReplaceComponent(nodeData.category || '', alt.id)}
                      className="w-full py-1.5 px-3 rounded-lg bg-[#B34230] hover:bg-[#963425] text-[#FFFDF8] text-xs font-semibold transition disabled:opacity-50 flex items-center justify-center gap-1.5 shadow-sm"
                    >
                      {isReplacing ? (
                        <>
                          <RefreshCw size={12} className="animate-spin" />
                          Revalidating...
                        </>
                      ) : (
                        'Swap This Component'
                      )}
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
};
