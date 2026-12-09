import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { PropertiesPanel } from '../components/panels/PropertiesPanel';
import { WorkflowNode } from '../components/nodes/WorkflowNode';
import { ReactFlowProvider } from '@xyflow/react';

describe('Workflow Canvas & Properties Panel Tests', () => {
  it('1. PropertiesPanel displays hardware specs, price, seller, and ML predictions', () => {
    const mockData = {
      kind: 'component' as const,
      category: 'cpu' as const,
      label: 'AMD Ryzen 5 7600',
      subtitle: 'AMD AM5 Processor',
      price: 18999,
      seller: 'MD Computers',
      priceBasis: 'Verified retailer observation',
      availability: 'available',
      specs: {
        cores: 6,
        threads: 12,
        socket: 'AM5',
        tdp_w: 65,
      },
      reason: 'Optimal mid-tier gaming processor with high IPC.',
      mlPrediction: {
        metric: 'Predicted Cinebench R23 Multi-Core',
        score: 14500,
        status: 'success' as const,
      },
      empiricalBenchmark: {
        metric: 'Cinebench R23 Multi-Core',
        score: 14200,
        source: 'Lab benchmark',
      },
      alternatives: [
        {
          id: 'cpu-r7-7700x',
          name: 'AMD Ryzen 7 7700X',
          brand: 'AMD',
          price: 28500,
          specs: { cores: 8, threads: 16 },
        },
      ],
    };

    const mockReplace = vi.fn();
    const mockClose = vi.fn();

    render(
      <PropertiesPanel
        nodeData={mockData}
        onClose={mockClose}
        onReplaceComponent={mockReplace}
      />
    );

    // Verify component info
    expect(screen.getByText('AMD Ryzen 5 7600')).toBeInTheDocument();
    expect(screen.getByText('₹18,999')).toBeInTheDocument();
    expect(screen.getByText('MD Computers')).toBeInTheDocument();
    expect(screen.getByText('Verified retailer observation')).toBeInTheDocument();

    // Verify ML estimate and empirical benchmark
    expect(screen.getByText('14,500 pts')).toBeInTheDocument();
    expect(screen.getByText('14,200 pts')).toBeInTheDocument();

    // Verify reason
    expect(screen.getByText(/Optimal mid-tier gaming processor/i)).toBeInTheDocument();

    // Expand alternatives drawer
    const altToggle = screen.getByText(/Compatible Alternatives/i);
    fireEvent.click(altToggle);

    expect(screen.getByText('AMD Ryzen 7 7700X')).toBeInTheDocument();
    expect(screen.getByText('₹28,500')).toBeInTheDocument();

    // Trigger swap
    const swapBtn = screen.getByRole('button', { name: /Swap This Component/i });
    fireEvent.click(swapBtn);
    expect(mockReplace).toHaveBeenCalledWith('cpu', 'cpu-r7-7700x');
  });

  it('2. WorkflowNode renders compact status badge, price, and handles', () => {
    const mockNodeProps: any = {
      id: 'n-gpu',
      data: {
        kind: 'component',
        category: 'gpu',
        label: 'NVIDIA RTX 4070 Super',
        subtitle: '12GB GDDR6X',
        status: 'recommended',
        price: 58999,
        specs: { vram_gb: 12 },
        mlPrediction: {
          metric: 'Predicted Time Spy Graphics',
          score: 21200,
          status: 'success',
        },
      },
      selected: false,
      type: 'workflowNode',
      zIndex: 1,
      isConnectable: true,
      xPos: 0,
      yPos: 0,
      dragging: false,
    };

    render(
      <ReactFlowProvider>
        <WorkflowNode {...mockNodeProps} />
      </ReactFlowProvider>
    );

    expect(screen.getByText('NVIDIA RTX 4070 Super')).toBeInTheDocument();
    expect(screen.getByText('12GB GDDR6X')).toBeInTheDocument();
    expect(screen.getByText('₹58,999')).toBeInTheDocument();
    expect(screen.getByText(/21,200 pts/i)).toBeInTheDocument();
    expect(screen.getByText(/Recommended/i)).toBeInTheDocument();
    // Compatibility badge
    expect(screen.getByText('Compatible')).toBeInTheDocument();
  });

  it('3. WorkflowNode removes why-selected description paragraphs from component canvas cards', () => {
    const mockNodeProps: any = {
      id: 'n-cpu',
      data: {
        kind: 'component',
        category: 'cpu',
        label: 'AMD Ryzen 5 7600',
        subtitle: 'AM5 Processor',
        description: 'Why selected: High single-core speed optimal for gaming workloads.',
        status: 'recommended',
        price: 18999,
      },
      selected: false,
      type: 'workflowNode',
    };

    render(
      <ReactFlowProvider>
        <WorkflowNode {...mockNodeProps} />
      </ReactFlowProvider>
    );

    expect(screen.getByText('AMD Ryzen 5 7600')).toBeInTheDocument();
    expect(screen.queryByText(/Why selected: High single-core speed/i)).not.toBeInTheDocument();
  });

  it('4. PropertiesPanel renders ML reliability status, OOF error range, warnings, and influential features', () => {
    const mockData = {
      kind: 'component' as const,
      category: 'gpu' as const,
      label: 'Intel Arc B580',
      subtitle: '12GB GDDR6',
      mlPrediction: {
        metric: 'Predicted 3DMark Time Spy Graphics',
        model: 'Ridge Regression (alpha=1.0)',
        score: 14500,
        status: 'success' as const,
        reliabilityStatus: 'LIMITED EVIDENCE' as const,
        coverageWarnings: ["'chipmaker' value 'Intel' has sparse training representation (2 observation(s))."],
        errorRange: { oof_mae: 1356.5, oof_p80_abs_error: 2357.6 },
        influentialFeatures: [
          { feature: 'memory_bandwidth_gbps', feature_type: 'numeric', oof_perm_r2_drop_mean: 0.364 },
          { feature: 'board_power_w', feature_type: 'numeric', oof_perm_r2_drop_mean: 0.219 },
        ],
      },
    };

    render(
      <PropertiesPanel
        nodeData={mockData}
        onClose={vi.fn()}
        onReplaceComponent={vi.fn()}
      />
    );

    expect(screen.getByText('LIMITED EVIDENCE')).toBeInTheDocument();
    expect(screen.getByText(/Specs stay within observed min–max training bounds/i)).toBeInTheDocument();
    expect(screen.getByText(/Empirical OOF MAE: ±1,356\.5 pts/i)).toBeInTheDocument();
    expect(screen.getByText(/sparse training representation/i)).toBeInTheDocument();
    expect(screen.getByText(/memory bandwidth gbps/i)).toBeInTheDocument();
  });

  it('4b. PropertiesPanel distinguishes OUTSIDE TRAINING RANGE from LIMITED EVIDENCE without claiming incompatibility', () => {
    const outOfRangeData = {
      kind: 'component' as const,
      category: 'gpu' as const,
      label: 'RTX 6000 Ada',
      subtitle: '48GB GDDR6',
      mlPrediction: {
        metric: 'Predicted 3DMark Time Spy Graphics',
        model: 'Ridge Regression (alpha=1.0)',
        score: 26500,
        status: 'success' as const,
        reliabilityStatus: 'OUTSIDE TRAINING RANGE' as const,
        coverageWarnings: ["'vram_gb' (48) is outside the observed training range (min–max: [2, 32])."],
      },
    };

    render(
      <PropertiesPanel
        nodeData={outOfRangeData}
        onClose={vi.fn()}
        onReplaceComponent={vi.fn()}
      />
    );

    expect(screen.getByText('OUTSIDE TRAINING RANGE')).toBeInTheDocument();
    expect(screen.getByText(/does not indicate hardware incompatibility/i)).toBeInTheDocument();
    expect(screen.getByText(/outside the observed training range/i)).toBeInTheDocument();
  });

  it('5. PropertiesPanel displays separate Product Lifecycle, Indian Market Evidence, and Market Notice', () => {
    const mockData = {
      kind: 'component' as const,
      category: 'gpu' as const,
      label: 'ASUS TUF RTX 3070 Ti OC',
      subtitle: 'ASUS',
      price: 48999,
      seller: 'MD Computers',
      priceBasis: 'Verified retailer observation',
      availability: 'unavailable',
      lifecycleStatus: 'DISCONTINUED' as const,
      indianMarketStatus: 'VERIFIED_INDIAN_LISTING' as const,
      marketStatusWarning:
        'Discontinued/legacy product; excluded from default new-purchase recommendations. Recorded Indian seller listing is currently out of stock; price is historical evidence.',
    };

    render(
      <PropertiesPanel
        nodeData={mockData}
        onClose={vi.fn()}
        onReplaceComponent={vi.fn()}
      />
    );

    expect(screen.getByText('Product Lifecycle:')).toBeInTheDocument();
    expect(screen.getByText('DISCONTINUED')).toBeInTheDocument();
    expect(screen.getByText('Indian Market Evidence:')).toBeInTheDocument();
    expect(screen.getByText('VERIFIED INDIAN LISTING')).toBeInTheDocument();
    expect(screen.getByText('Stock Availability:')).toBeInTheDocument();
    expect(screen.getByText('unavailable')).toBeInTheDocument();
    expect(screen.getByText(/Market & Availability Notice/i)).toBeInTheDocument();
    expect(screen.getByText(/Discontinued\/legacy product/i)).toBeInTheDocument();
  });
});
