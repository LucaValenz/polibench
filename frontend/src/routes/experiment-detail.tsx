import { useEffect, useState } from 'react'
import { useLoaderData, useNavigate } from 'react-router'
import { PageHeader, Badge, DataTable } from '../components'
import type { Column } from '../components'
import { experimentService } from '../services'
import type {
  ExperimentPublic,
  ExperimentMetrics,
  MetricImportPublic,
  MetricPublic,
  Split,
} from '../models'
import type { Params } from 'react-router'

const POLL_INTERVAL_MS = 3000

function statusVariant(status: string): 'success' | 'error' | 'warning' | 'info' {
  if (status === 'finished') return 'success'
  if (status === 'failed') return 'error'
  if (status === 'running') return 'info'
  return 'warning'
}

const metricColumns: Column<MetricPublic>[] = [
  { key: 'metric', header: 'Metric', render: (m) => m.metric },
  {
    key: 'value',
    header: 'Value',
    render: (m) => <span title={String(m.value)}>{m.value.toFixed(6)}</span>,
  },
  { key: 'direction', header: 'Direction', render: (m) => m.direction },
]

export async function loader({ params }: { params: Params }) {
  const uuid = params.uuid as string
  const [experiment, imports] = await Promise.all([
    experimentService.getByUuid(uuid),
    experimentService.listMetricImports(uuid).catch(() => []),
  ])

  let metrics: ExperimentMetrics | null = null
  try {
    metrics = await experimentService.getMetrics(uuid)
  } catch {
    // no metrics yet
  }
  return { experiment, metrics, imports }
}

export default function ExperimentDetail() {
  const loaderData = useLoaderData() as {
    imports: MetricImportPublic[]
    experiment: ExperimentPublic
    metrics: ExperimentMetrics | null
  }
  const navigate = useNavigate()

  const [experiment, setExperiment] = useState<ExperimentPublic>(loaderData.experiment)
  const [metrics, setMetrics] = useState<ExperimentMetrics | null>(loaderData.metrics)
  const [imports, setImports] = useState<MetricImportPublic[]>(loaderData.imports)

  useEffect(() => {
    setExperiment(loaderData.experiment)
    setMetrics(loaderData.metrics)
    setImports(loaderData.imports)
  }, [loaderData])

  const isEvaluating =
    Boolean(experiment.elliot_evaluation) &&
    (experiment.status === 'queued' || experiment.status === 'running')

  useEffect(() => {
    if (!isEvaluating) return

    let cancelled = false
    const timer = window.setInterval(async () => {
      try {
        const latest = await experimentService.getByUuid(experiment.uuid)
        if (cancelled) return
        setExperiment(latest)

        if (latest.status === 'finished' || latest.status === 'failed') {
          window.clearInterval(timer)
          if (latest.status === 'finished') {
            const loadedMetrics = await experimentService.getMetrics(latest.uuid).catch(() => null)
            if (!cancelled && loadedMetrics) {
              setMetrics(loadedMetrics)
            }
          }
        }
      } catch {
        // Ignore transient network errors while polling.
      }
    }, POLL_INTERVAL_MS)

    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [experiment.uuid, isEvaluating])

  const splitKeys: Split[] = []
  if (metrics) {
    for (const key of Object.keys(metrics.metrics_by_split)) {
      splitKeys.push(key as Split)
    }
  }

  const elliotEval = experiment.elliot_evaluation

  return (
    <div className='page container'>
      <PageHeader title={experiment.run_name || 'Experiment'}>
        <Badge text={experiment.status} variant={statusVariant(experiment.status)} />
        <button
          type='button'
          className='btn btn--primary btn--sm'
          onClick={() => navigate(`/experiments/${experiment.uuid}/metrics/new`)}
        >
          Import Metrics CSV
        </button>
      </PageHeader>

      {isEvaluating && (
        <div
          className='elliot-status-banner elliot-status-banner--running'
          role='status'
          aria-live='polite'
        >
          <strong>Elliot evaluation in progress ({experiment.status}).</strong> ProxyRecommender is
          computing the requested metrics in background; this page updates automatically every 3
          seconds.
        </div>
      )}

      {experiment.status === 'failed' && elliotEval?.error_message && (
        <div className='elliot-status-banner elliot-status-banner--failed' role='alert'>
          <strong>Elliot evaluation failed:</strong> {elliotEval.error_message}
        </div>
      )}

      <section className='detail-section'>
        <h2 className='detail-section__title'>Run details</h2>
        <div className='detail-grid'>
          <div className='detail-field'>
            <div className='detail-field__label'>Status</div>
            <div className='detail-field__value'>{experiment.status}</div>
          </div>
          {experiment.pipeline_uuid && (
            <div className='detail-field'>
              <div className='detail-field__label'>Pipeline</div>
              <div className='detail-field__value'>
                <a href={`/pipelines/${experiment.pipeline_uuid}`}>{experiment.pipeline_uuid}</a>
              </div>
            </div>
          )}
          {experiment.seed !== null && (
            <div className='detail-field'>
              <div className='detail-field__label'>Seed</div>
              <div className='detail-field__value'>{experiment.seed}</div>
            </div>
          )}
          <div className='detail-field'>
            <div className='detail-field__label'>Created</div>
            <div className='detail-field__value'>
              {new Date(experiment.created_at).toLocaleString()}
            </div>
          </div>
          {experiment.finished_at && (
            <div className='detail-field'>
              <div className='detail-field__label'>Finished</div>
              <div className='detail-field__value'>
                {new Date(experiment.finished_at).toLocaleString()}
              </div>
            </div>
          )}
        </div>
      </section>

      {experiment.notes && (
        <section className='detail-section'>
          <h2 className='detail-section__title'>Notes</h2>
          <p className='detail-field__value'>{experiment.notes}</p>
        </section>
      )}

      {experiment.training_config && Object.keys(experiment.training_config).length > 0 && (
        <section className='detail-section'>
          <h2 className='detail-section__title'>Hyperparameters (Training config)</h2>
          <div className='detail-grid'>
            {Object.entries(experiment.training_config).map(([key, val]) => (
              <div key={key} className='detail-field'>
                <div className='detail-field__label'>{key}</div>
                <div className='detail-field__value'>{String(val)}</div>
              </div>
            ))}
          </div>
        </section>
      )}

      {elliotEval && (
        <section className='detail-section'>
          <h2 className='detail-section__title'>Elliot ProxyRecommender evaluation</h2>
          <div className='detail-grid'>
            <div className='detail-field'>
              <div className='detail-field__label'>Metrics</div>
              <div className='detail-field__value'>{elliotEval.metrics.join(', ')}</div>
            </div>
            <div className='detail-field'>
              <div className='detail-field__label'>Cutoffs (@k)</div>
              <div className='detail-field__value'>
                {elliotEval.cutoffs.map((k) => `@${k}`).join(', ')}
              </div>
            </div>
            <div className='detail-field'>
              <div className='detail-field__label'>Relevance threshold</div>
              <div className='detail-field__value'>{elliotEval.relevance_threshold}</div>
            </div>
            <div className='detail-field'>
              <div className='detail-field__label'>Target split</div>
              <div className='detail-field__value'>{elliotEval.split}</div>
            </div>
            {elliotEval.recs_filename && (
              <div className='detail-field'>
                <div className='detail-field__label'>Recommendations file</div>
                <div className='detail-field__value'>{elliotEval.recs_filename}</div>
              </div>
            )}
            {elliotEval.duration_seconds !== null && (
              <div className='detail-field'>
                <div className='detail-field__label'>Evaluation duration</div>
                <div className='detail-field__value'>
                  {elliotEval.duration_seconds.toFixed(2)} s
                </div>
              </div>
            )}
          </div>

          {elliotEval.log_tail && (
            <details className='elliot-log-details'>
              <summary>View Elliot execution log tail</summary>
              <pre>{elliotEval.log_tail}</pre>
            </details>
          )}
        </section>
      )}

      {imports.length > 0 && (
        <section className='detail-section'>
          <h2 className='detail-section__title'>Metric import jobs</h2>
          <div className='detail-grid'>
            {imports.map((job) => (
              <div key={job.uuid} className='detail-field'>
                <div className='detail-field__label'>{job.csv_filename}</div>
                <div className='detail-field__value'>
                  {job.status}
                  {job.error_message ? ` — ${job.error_message}` : ''}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {splitKeys.map((split) => (
        <section key={split} className='detail-section'>
          <h2 className='detail-section__title'>
            {'Metrics \u2014 '}
            {split}
          </h2>
          <DataTable
            columns={metricColumns}
            rows={metrics!.metrics_by_split[split]}
            rowKey={(m) => m.uuid}
          />
        </section>
      ))}
    </div>
  )
}
