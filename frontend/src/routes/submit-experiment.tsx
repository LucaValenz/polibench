import axios from 'axios'
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router'
import { Badge, PageHeader, parseTypedValue } from '../components'
import { datasetService, experimentService, mlModelService } from '../services'
import { useSnackBar } from '../contexts/snackbar'
import type {
  DatasetSummary,
  DatasetVersionSummary,
  ElliotSupportedMetric,
  HyperparamType,
  MLModelPublic,
  MLModelSummary,
  PipelineSummary,
  Split,
} from '../models'

type SubmissionMode = 'elliot' | 'manual'

interface CustomHyperparamRow {
  id: string
  key: string
  type: HyperparamType
  value: string
}

const PRIMARY_ELLIOT_METRICS = [
  'nDCG',
  'Precision',
  'Recall',
  'HR',
  'MRR',
  'MAP',
  'F1',
  'ItemCoverage',
]

const FALLBACK_ELLIOT_METRICS: ElliotSupportedMetric[] = [
  { elliot_name: 'nDCG', polibench_base: 'ndcg', direction: 'max', category: 'accuracy', cutoff_dependent: true },
  { elliot_name: 'Precision', polibench_base: 'precision', direction: 'max', category: 'accuracy', cutoff_dependent: true },
  { elliot_name: 'Recall', polibench_base: 'recall', direction: 'max', category: 'accuracy', cutoff_dependent: true },
  { elliot_name: 'HR', polibench_base: 'hr', direction: 'max', category: 'accuracy', cutoff_dependent: true },
  { elliot_name: 'MRR', polibench_base: 'mrr', direction: 'max', category: 'accuracy', cutoff_dependent: true },
  { elliot_name: 'MAP', polibench_base: 'map', direction: 'max', category: 'accuracy', cutoff_dependent: true },
  { elliot_name: 'F1', polibench_base: 'f1', direction: 'max', category: 'accuracy', cutoff_dependent: true },
  { elliot_name: 'ItemCoverage', polibench_base: 'itemcoverage', direction: 'max', category: 'coverage', cutoff_dependent: true },
  { elliot_name: 'Gini', polibench_base: 'gini', direction: 'max', category: 'diversity', cutoff_dependent: true },
  { elliot_name: 'SEntropy', polibench_base: 'sentropy', direction: 'max', category: 'diversity', cutoff_dependent: true },
  { elliot_name: 'EFD', polibench_base: 'efd', direction: 'max', category: 'novelty', cutoff_dependent: true },
  { elliot_name: 'EPC', polibench_base: 'epc', direction: 'max', category: 'novelty', cutoff_dependent: true },
  { elliot_name: 'ARP', polibench_base: 'arp', direction: 'min', category: 'bias', cutoff_dependent: true },
  { elliot_name: 'APLT', polibench_base: 'aplt', direction: 'max', category: 'bias', cutoff_dependent: true },
  { elliot_name: 'ACLT', polibench_base: 'aclt', direction: 'max', category: 'bias', cutoff_dependent: true },
  { elliot_name: 'MAE', polibench_base: 'mae', direction: 'min', category: 'rating', cutoff_dependent: false },
  { elliot_name: 'MSE', polibench_base: 'mse', direction: 'min', category: 'rating', cutoff_dependent: false },
  { elliot_name: 'RMSE', polibench_base: 'rmse', direction: 'min', category: 'rating', cutoff_dependent: false },
]

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

function parseCutoffsInput(raw: string): { cutoffs?: number[]; error?: string } {
  const parts = raw
    .split(',')
    .map((p) => p.trim())
    .filter((p) => p !== '')
  if (parts.length === 0) {
    return { error: 'Enter at least one positive integer cutoff (e.g. 10 or 5, 10).' }
  }
  const seen = new Set<number>()
  const cutoffs: number[] = []
  for (const part of parts) {
    if (!/^\d+$/.test(part)) {
      return { error: `Invalid cutoff '${part}': must be a positive integer.` }
    }
    const num = Number(part)
    if (!Number.isSafeInteger(num) || num <= 0) {
      return { error: `Invalid cutoff '${part}': must be greater than 0.` }
    }
    if (!seen.has(num)) {
      seen.add(num)
      cutoffs.push(num)
    }
  }
  cutoffs.sort((a, b) => a - b)
  return { cutoffs }
}

let customParamCounter = 0

export default function SubmitExperiment() {
  const navigate = useNavigate()
  const { showSnackBar } = useSnackBar()
  const [loading, setLoading] = useState(false)

  const [submissionMode, setSubmissionMode] = useState<SubmissionMode>('elliot')

  const [datasets, setDatasets] = useState<DatasetSummary[]>([])
  const [versions, setVersions] = useState<DatasetVersionSummary[]>([])
  const [pipelines, setPipelines] = useState<PipelineSummary[]>([])
  const [models, setModels] = useState<MLModelSummary[]>([])

  const [datasetUuid, setDatasetUuid] = useState('')
  const [datasetVersionUuid, setDatasetVersionUuid] = useState('')
  const [pipelineUuid, setPipelineUuid] = useState('')
  const [modelUuid, setModelUuid] = useState('')
  const [selectedModel, setSelectedModel] = useState<MLModelPublic | null>(null)
  const [loadingModel, setLoadingModel] = useState(false)
  const [hyperparamValues, setHyperparamValues] = useState<Record<string, string>>({})
  const [customParams, setCustomParams] = useState<CustomHyperparamRow[]>([])
  const [hyperparamError, setHyperparamError] = useState<string | null>(null)

  // Elliot ProxyRecommender state
  const [supportedMetrics, setSupportedMetrics] =
    useState<ElliotSupportedMetric[]>(FALLBACK_ELLIOT_METRICS)
  const [selectedMetrics, setSelectedMetrics] = useState<string[]>(['nDCG'])
  const [showAllMetrics, setShowAllMetrics] = useState(false)
  const [cutoffsInput, setCutoffsInput] = useState('10')
  const [relevanceThreshold, setRelevanceThreshold] = useState('0')
  const [evalSplit, setEvalSplit] = useState<Split>('test')
  const [recsFile, setRecsFile] = useState<File | null>(null)
  const [trainFile, setTrainFile] = useState<File | null>(null)
  const [testFile, setTestFile] = useState<File | null>(null)
  const [elliotError, setElliotError] = useState<string | null>(null)

  const [runName, setRunName] = useState('')
  const [seed, setSeed] = useState('')
  const [notes, setNotes] = useState('')

  useEffect(() => {
    datasetService.getAll().then(setDatasets)
    mlModelService.getAll().then(setModels)
    experimentService
      .getSupportedElliotMetrics()
      .then((loaded) => {
        if (loaded.length > 0) {
          setSupportedMetrics(loaded)
        }
      })
      .catch(() => {
        // Keep built-in fallback list when service catalog isn't loaded yet.
      })
  }, [])

  useEffect(() => {
    if (!datasetUuid) {
      setVersions([])
      setDatasetVersionUuid('')
      setPipelines([])
      setPipelineUuid('')
      return
    }
    datasetService
      .getVersions(datasetUuid)
      .then((loadedVersions) => {
        setVersions(loadedVersions)
        if (loadedVersions.length > 0) {
          setDatasetVersionUuid(loadedVersions[0].uuid)
        } else {
          setDatasetVersionUuid('')
        }
      })
      .catch(() => {
        setVersions([])
        setDatasetVersionUuid('')
        setPipelines([])
        setPipelineUuid('')
      })
  }, [datasetUuid])

  useEffect(() => {
    if (!datasetVersionUuid) {
      setPipelines([])
      setPipelineUuid('')
      return
    }
    datasetService
      .getVersionPipelines(datasetVersionUuid)
      .then((loadedPipelines) => {
        setPipelines(loadedPipelines)
        if (loadedPipelines.length > 0) {
          setPipelineUuid(loadedPipelines[0].uuid)
        } else {
          setPipelineUuid('')
        }
      })
      .catch(() => {
        setPipelines([])
        setPipelineUuid('')
      })
  }, [datasetVersionUuid])

  useEffect(() => {
    if (!modelUuid) {
      setSelectedModel(null)
      setHyperparamValues({})
      setCustomParams([])
      setHyperparamError(null)
      return
    }

    let cancelled = false
    setLoadingModel(true)
    setHyperparamError(null)

    mlModelService
      .getByUuid(modelUuid)
      .then((modelDetail) => {
        if (cancelled) return
        setSelectedModel(modelDetail)
        const initialValues: Record<string, string> = {}
        for (const hp of modelDetail.hyperparams_schema ?? []) {
          initialValues[hp.name] =
            hp.default !== null && hp.default !== undefined ? String(hp.default) : ''
        }
        setHyperparamValues(initialValues)
        setCustomParams([])
      })
      .catch(() => {
        if (cancelled) return
        setSelectedModel(null)
        setHyperparamValues({})
      })
      .finally(() => {
        if (!cancelled) setLoadingModel(false)
      })

    return () => {
      cancelled = true
    }
  }, [modelUuid])

  const handleToggleMetric = (elliotName: string) => {
    setSelectedMetrics((prev) =>
      prev.includes(elliotName) ? prev.filter((m) => m !== elliotName) : [...prev, elliotName],
    )
    if (elliotError) setElliotError(null)
  }

  const handleAddCustomParam = () => {
    customParamCounter += 1
    setCustomParams((prev) => [
      ...prev,
      { id: `custom-hp-${customParamCounter}`, key: '', type: 'string', value: '' },
    ])
  }

  const handleUpdateCustomParam = (id: string, patch: Partial<CustomHyperparamRow>) => {
    setCustomParams((prev) =>
      prev.map((row) => {
        if (row.id !== id) return row
        const updated = { ...row, ...patch }
        if (patch.type && patch.type !== row.type) {
          updated.value = ''
        }
        return updated
      }),
    )
    if (hyperparamError) setHyperparamError(null)
  }

  const handleRemoveCustomParam = (id: string) => {
    setCustomParams((prev) => prev.filter((row) => row.id !== id))
    if (hyperparamError) setHyperparamError(null)
  }

  const buildTrainingConfig = (): { config?: Record<string, unknown>; error?: string } => {
    const config: Record<string, unknown> = {}
    const schema = selectedModel?.hyperparams_schema ?? []
    const schemaNames = new Set(schema.map((hp) => hp.name))

    for (const hp of schema) {
      const raw = hyperparamValues[hp.name] ?? ''
      if (raw.trim() === '') {
        if (hp.required) {
          return { error: `Hyperparameter '${hp.name}' is required.` }
        }
        continue
      }
      const parsed = parseTypedValue(raw, hp.type, hp.name)
      if (parsed.error) {
        return { error: parsed.error }
      }
      if (parsed.value !== undefined) {
        config[hp.name] = parsed.value
      }
    }

    const seenCustom = new Set<string>()
    for (const row of customParams) {
      const cleanKey = row.key.trim()
      const cleanVal = row.value.trim()
      if (cleanKey === '' && cleanVal === '') {
        continue
      }
      if (cleanKey === '') {
        return { error: 'Custom hyperparameter name cannot be empty.' }
      }
      if (schemaNames.has(cleanKey) || seenCustom.has(cleanKey)) {
        return { error: `Duplicate hyperparameter name: '${cleanKey}'.` }
      }
      if (cleanVal === '') {
        return { error: `Provide a value for custom hyperparameter '${cleanKey}'.` }
      }
      const parsed = parseTypedValue(row.value, row.type, cleanKey)
      if (parsed.error) {
        return { error: parsed.error }
      }
      seenCustom.add(cleanKey)
      config[cleanKey] = parsed.value
    }

    return { config: Object.keys(config).length > 0 ? config : undefined }
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!datasetVersionUuid || !pipelineUuid || !modelUuid) {
      showSnackBar('Please select dataset version, pipeline and model.', 'error')
      return
    }
    const { config: trainingConfig, error } = buildTrainingConfig()
    if (error) {
      setHyperparamError(error)
      showSnackBar(error, 'error')
      return
    }
    setHyperparamError(null)

    if (submissionMode === 'elliot') {
      if (!recsFile || !trainFile || !testFile) {
        const msg = 'Please select recs.tsv, train.tsv and test.tsv files.'
        setElliotError(msg)
        showSnackBar(msg, 'error')
        return
      }
      if (selectedMetrics.length === 0) {
        const msg = 'Select at least one Elliot evaluation metric.'
        setElliotError(msg)
        showSnackBar(msg, 'error')
        return
      }
      const parsedCutoffs = parseCutoffsInput(cutoffsInput)
      if (parsedCutoffs.error || !parsedCutoffs.cutoffs) {
        const msg = parsedCutoffs.error ?? 'Invalid cutoffs.'
        setElliotError(msg)
        showSnackBar(msg, 'error')
        return
      }
      const parsedThreshold =
        relevanceThreshold.trim() === '' ? 0 : Number(relevanceThreshold.trim())
      if (!Number.isFinite(parsedThreshold)) {
        const msg = 'Relevance threshold must be a valid finite number.'
        setElliotError(msg)
        showSnackBar(msg, 'error')
        return
      }
      setElliotError(null)
      setLoading(true)
      try {
        const formData = new FormData()
        formData.append('pipeline_uuid', pipelineUuid)
        formData.append('model_uuid', modelUuid)
        formData.append('metrics', JSON.stringify(selectedMetrics))
        formData.append('cutoffs', JSON.stringify(parsedCutoffs.cutoffs))
        formData.append('relevance_threshold', String(parsedThreshold))
        formData.append('split', evalSplit)
        if (runName.trim()) formData.append('run_name', runName.trim())
        if (seed.trim()) formData.append('seed', seed.trim())
        if (notes.trim()) formData.append('notes', notes.trim())
        if (trainingConfig) formData.append('training_config', JSON.stringify(trainingConfig))
        formData.append('recs_file', recsFile)
        formData.append('train_file', trainFile)
        formData.append('test_file', testFile)

        const experiment = await experimentService.evaluateWithElliot(formData)
        showSnackBar('Experiment queued for Elliot evaluation!', 'success')
        navigate('/experiments/' + experiment.uuid)
      } catch (err) {
        const detail =
          axios.isAxiosError(err) && typeof err.response?.data?.detail === 'string'
            ? err.response.data.detail
            : 'Error submitting experiment for Elliot evaluation.'
        setElliotError(detail)
        showSnackBar(detail, 'error')
      } finally {
        setLoading(false)
      }
      return
    }

    setLoading(true)
    try {
      const experiment = await experimentService.create({
        pipeline_uuid: pipelineUuid,
        model_uuid: modelUuid,
        run_name: runName.trim() || undefined,
        seed: seed ? Number(seed) : undefined,
        notes: notes.trim() || undefined,
        training_config: trainingConfig,
      })
      showSnackBar('Experiment submitted!', 'success')
      navigate('/experiments/' + experiment.uuid)
    } catch {
      showSnackBar('Error submitting experiment.', 'error')
    } finally {
      setLoading(false)
    }
  }

  const modelSchema = selectedModel?.hyperparams_schema ?? []
  const visibleMetrics = showAllMetrics
    ? supportedMetrics
    : supportedMetrics.filter(
        (m) =>
          PRIMARY_ELLIOT_METRICS.includes(m.elliot_name) ||
          selectedMetrics.includes(m.elliot_name),
      )

  return (
    <div className='page container container--narrow'>
      <PageHeader title='Submit Experiment' />

      <form className='form' onSubmit={handleSubmit}>
        <fieldset className='hp-section'>
          <legend className='hp-section__legend'>Evaluation Mode</legend>
          <div className='eval-mode-grid'>
            <label
              htmlFor='mode-elliot'
              className={`eval-mode-card${submissionMode === 'elliot' ? ' eval-mode-card--active' : ''}`}
            >
              <input
                id='mode-elliot'
                type='radio'
                name='submission_mode'
                value='elliot'
                checked={submissionMode === 'elliot'}
                onChange={() => setSubmissionMode('elliot')}
              />
              <span className='eval-mode-card__body'>
                <span className='eval-mode-card__title'>
                  Evaluate with Elliot (ProxyRecommender)
                </span>
                <span className='eval-mode-card__desc'>
                  Upload recommendations and fixed train/test TSV files to compute metrics
                  automatically in background.
                </span>
              </span>
            </label>

            <label
              htmlFor='mode-manual'
              className={`eval-mode-card${submissionMode === 'manual' ? ' eval-mode-card--active' : ''}`}
            >
              <input
                id='mode-manual'
                type='radio'
                name='submission_mode'
                value='manual'
                checked={submissionMode === 'manual'}
                onChange={() => setSubmissionMode('manual')}
              />
              <span className='eval-mode-card__body'>
                <span className='eval-mode-card__title'>Manual (import CSV later)</span>
                <span className='eval-mode-card__desc'>
                  Register experiment metadata now and upload precomputed metrics via CSV on the
                  detail page.
                </span>
              </span>
            </label>
          </div>
        </fieldset>

        <div className='field'>
          <label className='field__label' htmlFor='exp-dataset'>
            Dataset
          </label>
          <select
            id='exp-dataset'
            name='dataset_uuid'
            className='field__input'
            value={datasetUuid}
            onChange={(e) => setDatasetUuid(e.target.value)}
            required
          >
            <option value=''>Select a dataset...</option>
            {datasets.map((d) => (
              <option key={d.uuid} value={d.uuid}>
                {d.name} ({d.task})
              </option>
            ))}
          </select>
        </div>

        <div className='field'>
          <label className='field__label' htmlFor='exp-version'>
            Dataset Version
          </label>
          <select
            id='exp-version'
            name='dataset_version_uuid'
            className='field__input'
            value={datasetVersionUuid}
            onChange={(e) => setDatasetVersionUuid(e.target.value)}
            required
            disabled={!datasetUuid || versions.length === 0}
          >
            <option value=''>
              {datasetUuid ? 'Select a version...' : 'Select dataset first...'}
            </option>
            {versions.map((v) => (
              <option key={v.uuid} value={v.uuid}>
                v{v.version} ({v.status})
              </option>
            ))}
          </select>
        </div>

        <div className='field'>
          <label className='field__label' htmlFor='exp-pipeline'>
            Pipeline
          </label>
          <select
            id='exp-pipeline'
            name='pipeline_uuid'
            className='field__input'
            value={pipelineUuid}
            onChange={(e) => setPipelineUuid(e.target.value)}
            required
            disabled={!datasetVersionUuid || pipelines.length === 0}
          >
            <option value=''>
              {datasetVersionUuid ? 'Select a pipeline...' : 'Select version first...'}
            </option>
            {pipelines.map((p) => (
              <option key={p.uuid} value={p.uuid}>
                {p.code} ({p.status}, {p.steps_count} steps)
              </option>
            ))}
          </select>
        </div>

        <div className='field'>
          <label className='field__label' htmlFor='exp-model'>
            Model
          </label>
          <select
            id='exp-model'
            name='model_uuid'
            className='field__input'
            value={modelUuid}
            onChange={(e) => setModelUuid(e.target.value)}
            required
          >
            <option value=''>Select a model...</option>
            {models.map((m) => (
              <option key={m.uuid} value={m.uuid}>
                {m.name}
              </option>
            ))}
          </select>
        </div>

        {modelUuid && (
          <fieldset className='hp-section'>
            <div className='hp-section__header'>
              <legend className='hp-section__legend'>
                Hyperparameters{selectedModel ? ` (${selectedModel.name})` : ''}
              </legend>
              <button
                type='button'
                className='btn btn--outline btn--sm'
                onClick={handleAddCustomParam}
                disabled={loadingModel}
              >
                + Add Custom Parameter
              </button>
            </div>

            {hyperparamError && (
              <p className='field__error' role='alert'>
                {hyperparamError}
              </p>
            )}

            {loadingModel ? (
              <p className='hp-section__empty'>Loading model hyperparameters...</p>
            ) : (
              <>
                {modelSchema.length === 0 && customParams.length === 0 && (
                  <p className='hp-section__empty'>
                    This model has no predefined hyperparameters schema. You can add custom
                    parameters for this run.
                  </p>
                )}

                {modelSchema.map((hp) => {
                  const inputId = `exp-hp-${hp.name}`
                  const hintId = hp.description ? `${inputId}-hint` : undefined
                  const val = hyperparamValues[hp.name] ?? ''

                  return (
                    <div key={hp.name} className='field'>
                      <label className='field__label' htmlFor={inputId}>
                        <code>{hp.name}</code> <Badge text={hp.type} variant='info' />
                        {hp.required && <span aria-hidden='true'> *</span>}
                      </label>

                      {hp.type === 'bool' ? (
                        <select
                          id={inputId}
                          name={`hp_${hp.name}`}
                          className='field__input'
                          value={val}
                          required={hp.required}
                          aria-describedby={hintId}
                          onChange={(e) => {
                            setHyperparamValues((prev) => ({ ...prev, [hp.name]: e.target.value }))
                            if (hyperparamError) setHyperparamError(null)
                          }}
                        >
                          <option value=''>Not set</option>
                          <option value='true'>true</option>
                          <option value='false'>false</option>
                        </select>
                      ) : (
                        <input
                          id={inputId}
                          name={`hp_${hp.name}`}
                          type={hp.type === 'int' || hp.type === 'float' ? 'number' : 'text'}
                          step={hp.type === 'int' ? '1' : hp.type === 'float' ? 'any' : undefined}
                          inputMode={
                            hp.type === 'int'
                              ? 'numeric'
                              : hp.type === 'float'
                                ? 'decimal'
                                : undefined
                          }
                          className='field__input'
                          placeholder={
                            hp.default !== null && hp.default !== undefined
                              ? String(hp.default)
                              : `Enter ${hp.type} value`
                          }
                          value={val}
                          required={hp.required}
                          aria-describedby={hintId}
                          onChange={(e) => {
                            setHyperparamValues((prev) => ({ ...prev, [hp.name]: e.target.value }))
                            if (hyperparamError) setHyperparamError(null)
                          }}
                        />
                      )}

                      {hp.description && (
                        <span id={hintId} className='field__hint'>
                          {hp.description}
                        </span>
                      )}
                    </div>
                  )
                })}

                {customParams.length > 0 && (
                  <div className='hp-list'>
                    {customParams.map((row, idx) => (
                      <div key={row.id} className='hp-custom-row'>
                        <div className='field'>
                          <label className='field__label' htmlFor={`${row.id}-key`}>
                            Custom Name
                          </label>
                          <input
                            id={`${row.id}-key`}
                            name={`custom_hp_key_${idx}`}
                            className='field__input'
                            placeholder='e.g. dropout'
                            autoCorrect='off'
                            autoCapitalize='none'
                            spellCheck={false}
                            value={row.key}
                            onChange={(e) =>
                              handleUpdateCustomParam(row.id, { key: e.target.value })
                            }
                          />
                        </div>

                        <div className='field'>
                          <label className='field__label' htmlFor={`${row.id}-type`}>
                            Type
                          </label>
                          <select
                            id={`${row.id}-type`}
                            name={`custom_hp_type_${idx}`}
                            className='field__input'
                            value={row.type}
                            onChange={(e) =>
                              handleUpdateCustomParam(row.id, {
                                type: e.target.value as HyperparamType,
                              })
                            }
                          >
                            <option value='int'>int</option>
                            <option value='float'>float</option>
                            <option value='string'>string</option>
                            <option value='bool'>bool</option>
                          </select>
                        </div>

                        <div className='field'>
                          <label className='field__label' htmlFor={`${row.id}-val`}>
                            Value
                          </label>
                          {row.type === 'bool' ? (
                            <select
                              id={`${row.id}-val`}
                              name={`custom_hp_val_${idx}`}
                              className='field__input'
                              value={row.value}
                              onChange={(e) =>
                                handleUpdateCustomParam(row.id, { value: e.target.value })
                              }
                            >
                              <option value=''>Select...</option>
                              <option value='true'>true</option>
                              <option value='false'>false</option>
                            </select>
                          ) : (
                            <input
                              id={`${row.id}-val`}
                              name={`custom_hp_val_${idx}`}
                              type={row.type === 'int' || row.type === 'float' ? 'number' : 'text'}
                              step={
                                row.type === 'int' ? '1' : row.type === 'float' ? 'any' : undefined
                              }
                              className='field__input'
                              placeholder='Value'
                              value={row.value}
                              onChange={(e) =>
                                handleUpdateCustomParam(row.id, { value: e.target.value })
                              }
                            />
                          )}
                        </div>

                        <button
                          type='button'
                          className='btn btn--ghost btn--sm'
                          onClick={() => handleRemoveCustomParam(row.id)}
                        >
                          Remove
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}
          </fieldset>
        )}

        {submissionMode === 'elliot' && (
          <fieldset className='hp-section'>
            <div className='hp-section__header'>
              <legend className='hp-section__legend'>
                Elliot ProxyRecommender Files &amp; Metrics
              </legend>
              {supportedMetrics.length > PRIMARY_ELLIOT_METRICS.length && (
                <button
                  type='button'
                  className='btn btn--outline btn--sm'
                  aria-expanded={showAllMetrics}
                  onClick={() => setShowAllMetrics((prev) => !prev)}
                >
                  {showAllMetrics
                    ? 'Show common metrics'
                    : `Show all metrics (${supportedMetrics.length})`}
                </button>
              )}
            </div>

            {elliotError && (
              <p className='field__error' role='alert'>
                {elliotError}
              </p>
            )}

            <div className='field'>
              <label className='field__label' htmlFor='elliot-recs-file'>
                Recommendations TSV (<code>recs.tsv</code>) <span aria-hidden='true'>*</span>
              </label>
              <input
                id='elliot-recs-file'
                name='recs_file'
                type='file'
                accept='.tsv,.txt,text/tab-separated-values,text/plain'
                className='field__input file-input'
                required
                aria-describedby='elliot-recs-hint'
                onChange={(e) => {
                  setRecsFile(e.target.files?.[0] ?? null)
                  if (elliotError) setElliotError(null)
                }}
              />
              <span id='elliot-recs-hint' className='field__hint'>
                Tab-separated columns: <code>userId</code>, <code>itemId</code>,{' '}
                <code>score</code>.
                {recsFile ? ` Selected: ${recsFile.name} (${formatBytes(recsFile.size)})` : ''}
              </span>
            </div>

            <div className='field'>
              <label className='field__label' htmlFor='elliot-train-file'>
                Training split TSV (<code>train.tsv</code>) <span aria-hidden='true'>*</span>
              </label>
              <input
                id='elliot-train-file'
                name='train_file'
                type='file'
                accept='.tsv,.txt,text/tab-separated-values,text/plain'
                className='field__input file-input'
                required
                aria-describedby='elliot-train-hint'
                onChange={(e) => {
                  setTrainFile(e.target.files?.[0] ?? null)
                  if (elliotError) setElliotError(null)
                }}
              />
              <span id='elliot-train-hint' className='field__hint'>
                Fixed training interactions used by Elliot to build candidate items.
                {trainFile ? ` Selected: ${trainFile.name} (${formatBytes(trainFile.size)})` : ''}
              </span>
            </div>

            <div className='field'>
              <label className='field__label' htmlFor='elliot-test-file'>
                Test split TSV (<code>test.tsv</code>) <span aria-hidden='true'>*</span>
              </label>
              <input
                id='elliot-test-file'
                name='test_file'
                type='file'
                accept='.tsv,.txt,text/tab-separated-values,text/plain'
                className='field__input file-input'
                required
                aria-describedby='elliot-test-hint'
                onChange={(e) => {
                  setTestFile(e.target.files?.[0] ?? null)
                  if (elliotError) setElliotError(null)
                }}
              />
              <span id='elliot-test-hint' className='field__hint'>
                Ground-truth interactions against which Elliot evaluates the recommendations.
                {testFile ? ` Selected: ${testFile.name} (${formatBytes(testFile.size)})` : ''}
              </span>
            </div>

            <div className='field'>
              <span className='field__label'>
                Metrics ({selectedMetrics.length} selected) <span aria-hidden='true'>*</span>
              </span>
              <div className='metric-chips-grid'>
                {visibleMetrics.map((m) => {
                  const checked = selectedMetrics.includes(m.elliot_name)
                  const checkboxId = `elliot-metric-${m.polibench_base}`
                  return (
                    <label
                      key={m.elliot_name}
                      htmlFor={checkboxId}
                      className={`metric-chip${checked ? ' metric-chip--checked' : ''}`}
                    >
                      <span className='metric-chip__left'>
                        <input
                          id={checkboxId}
                          type='checkbox'
                          name='elliot_metrics'
                          value={m.elliot_name}
                          checked={checked}
                          onChange={() => handleToggleMetric(m.elliot_name)}
                        />
                        <span>{m.elliot_name}</span>
                      </span>
                      <span className='metric-chip__dir'>{m.direction}</span>
                    </label>
                  )
                })}
              </div>
            </div>

            <div className='elliot-params-grid'>
              <div className='field'>
                <label className='field__label' htmlFor='elliot-cutoffs'>
                  Cutoffs (<code>@k</code>) <span aria-hidden='true'>*</span>
                </label>
                <input
                  id='elliot-cutoffs'
                  name='cutoffs'
                  type='text'
                  className='field__input'
                  placeholder='10 or 5, 10'
                  autoCorrect='off'
                  autoCapitalize='none'
                  spellCheck={false}
                  required
                  aria-describedby='elliot-cutoffs-hint'
                  value={cutoffsInput}
                  onChange={(e) => {
                    setCutoffsInput(e.target.value)
                    if (elliotError) setElliotError(null)
                  }}
                />
                <span id='elliot-cutoffs-hint' className='field__hint'>
                  Comma-separated positive integers (e.g. <code>10</code> or <code>5, 10</code>).
                </span>
              </div>

              <div className='field'>
                <label className='field__label' htmlFor='elliot-rel-threshold'>
                  Relevance threshold
                </label>
                <input
                  id='elliot-rel-threshold'
                  name='relevance_threshold'
                  type='number'
                  step='any'
                  inputMode='decimal'
                  className='field__input'
                  aria-describedby='elliot-rel-hint'
                  value={relevanceThreshold}
                  onChange={(e) => {
                    setRelevanceThreshold(e.target.value)
                    if (elliotError) setElliotError(null)
                  }}
                />
                <span id='elliot-rel-hint' className='field__hint'>
                  Default <code>0</code> (all test items relevant).
                </span>
              </div>

              <div className='field'>
                <label className='field__label' htmlFor='elliot-split'>
                  Target split
                </label>
                <select
                  id='elliot-split'
                  name='split'
                  className='field__input'
                  value={evalSplit}
                  onChange={(e) => setEvalSplit(e.target.value as Split)}
                >
                  <option value='test'>test</option>
                  <option value='validation'>validation</option>
                </select>
                <span className='field__hint'>Leaderboard split label.</span>
              </div>
            </div>
          </fieldset>
        )}

        <div className='field'>
          <label className='field__label' htmlFor='exp-run'>
            Run Name
          </label>
          <input
            id='exp-run'
            name='run_name'
            className='field__input'
            placeholder='e.g. itemknn-ml1m-k50'
            value={runName}
            onChange={(e) => setRunName(e.target.value)}
          />
        </div>

        <div className='field'>
          <label className='field__label' htmlFor='exp-seed'>
            Seed
          </label>
          <input
            id='exp-seed'
            name='seed'
            type='number'
            className='field__input'
            placeholder='42'
            value={seed}
            onChange={(e) => setSeed(e.target.value)}
          />
        </div>

        <div className='field'>
          <label className='field__label' htmlFor='exp-notes'>
            Notes
          </label>
          <textarea
            id='exp-notes'
            name='notes'
            className='field__input'
            rows={3}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
          />
        </div>

        <div className='form__actions'>
          <button type='submit' className='btn btn--primary' disabled={loading}>
            {loading
              ? submissionMode === 'elliot'
                ? 'Uploading & Queueing...'
                : 'Submitting...'
              : submissionMode === 'elliot'
                ? 'Submit & Evaluate with Elliot'
                : 'Submit Experiment'}
          </button>
          <button type='button' className='btn btn--outline' onClick={() => navigate(-1)}>
            Cancel
          </button>
        </div>
      </form>
    </div>
  )
}
