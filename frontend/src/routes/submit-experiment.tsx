import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router'
import { Badge, PageHeader, parseTypedValue } from '../components'
import { datasetService, experimentService, mlModelService } from '../services'
import { useSnackBar } from '../contexts/snackbar'
import type {
  DatasetSummary,
  DatasetVersionSummary,
  HyperparamType,
  MLModelPublic,
  MLModelSummary,
  PipelineSummary,
} from '../models'

interface CustomHyperparamRow {
  id: string
  key: string
  type: HyperparamType
  value: string
}

let customParamCounter = 0

export default function SubmitExperiment() {
  const navigate = useNavigate()
  const { showSnackBar } = useSnackBar()
  const [loading, setLoading] = useState(false)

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

  const [runName, setRunName] = useState('')
  const [seed, setSeed] = useState('')
  const [notes, setNotes] = useState('')

  useEffect(() => {
    datasetService.getAll().then(setDatasets)
    mlModelService.getAll().then(setModels)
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

  return (
    <div className='page container container--narrow'>
      <PageHeader title='Submit Experiment' />

      <form className='form' onSubmit={handleSubmit}>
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
                        <code>{hp.name}</code>{' '}
                        <Badge text={hp.type} variant='info' />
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

        <div className='field'>
          <label className='field__label' htmlFor='exp-run'>
            Run Name
          </label>
          <input
            id='exp-run'
            name='run_name'
            className='field__input'
            placeholder='e.g. baseline-v1'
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
            {loading ? 'Submitting...' : 'Submit Experiment'}
          </button>
          <button type='button' className='btn btn--outline' onClick={() => navigate(-1)}>
            Cancel
          </button>
        </div>
      </form>
    </div>
  )
}
