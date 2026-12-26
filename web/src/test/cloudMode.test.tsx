import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { LeftPanel } from '../components/LeftPanel';
import type { CloudDatasetEntry, CloudStatus } from '../types/auralix';

const CLOUD_STATUS: CloudStatus = {
  enabled_default: false,
  auto_fallback_local: true,
  machine_shape: 'NvidiaTeslaT4',
  queue_timeout_seconds: 300,
  processing_timeout_seconds: 900,
  engine_version: 'abcdef123456',
  auth: {
    kaggle_installed: false,
    configured: false,
    auth_method: 'none',
    username: null,
    hint: 'Place access_token or kaggle.json in ~/.kaggle/.',
  },
  job_dataset_count: 1,
};

const DATASET: CloudDatasetEntry = {
  slug: 'user/auralix-job-1234',
  job_key: '1234',
  engine_version: 'abcdef123456',
  local_dir: 'data/cloud_jobs/1234',
  size_bytes: 1024,
  created_at: 1000,
};

describe('Cloud Mode (Kaggle) UI', () => {
  it('shows toggle, setup hint when unconfigured, and requires confirmation to remove job datasets', async () => {
    const onCloudToggle = vi.fn();
    const onDeleteDatasets = vi.fn().mockResolvedValue(undefined);

    render(
      <LeftPanel
        song={null}
        songs={[]}
        onSelectSong={vi.fn()}
        objects={[]}
        selectedId=""
        onSelectObject={vi.fn()}
        onUpload={vi.fn()}
        previewMode={false}
        onPreviewModeChange={vi.fn()}
        cloudMode={true}
        onCloudModeChange={onCloudToggle}
        cloudStatus={CLOUD_STATUS}
        cloudDatasets={[DATASET]}
        onDeleteCloudDatasets={onDeleteDatasets}
        onCancelJob={vi.fn()}
        isPreviewClip={false}
        originalDuration={0}
        loadingAudio={false}
        onSeparate={vi.fn()}
        separationJob={null}
        renderJob={null}
        onExportWav={vi.fn()}
        isPlaying={false}
        loopEnabled={false}
        onToggleLoop={vi.fn()}
        canPlay={false}
        currentTime={0}
        duration={0}
        onTogglePlay={vi.fn()}
        onSeek={vi.fn()}
        onToggleMute={vi.fn()}
        onToggleSolo={vi.fn()}
        errorMsg={null}
      />
    );

    expect(screen.getByText(/Cloud Mode \(Kaggle\)/i)).toBeInTheDocument();
    expect(screen.getByText('SETUP NEEDED')).toBeInTheDocument();

    // Clicking Remove must ask for confirmation before calling delete
    fireEvent.click(screen.getByRole('button', { name: /Remove Old Job Datasets/i }));
    expect(onDeleteDatasets).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'Confirm' }));
    expect(onDeleteDatasets).toHaveBeenCalledTimes(1);
  });
});
