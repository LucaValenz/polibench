import { useState } from 'react'
import { useLoaderData } from 'react-router'
import {
  Badge,
  DataTable,
  HyperparamSchemaEditor,
  PageHeader,
  definitionsToDrafts,
  draftsToDefinitions,
} from '../components'
import type { Column, HyperparamDraft } from '../components'
import { useAuth } from '../contexts/auth'
import { useSnackBar } from '../contexts/snackbar'
import { mlModelService } from '../services'
import type { HyperparamDefinition, MLModelPublic } from '../models'
import type { Params } from 'react-router'

export async function loader({ params }: { params: Params }) {
  const model = await mlModelService.getByUuid(params.uuid as string)
  return { model }
}

const schemaColumns: Column<HyperparamDefinition>[] = [
  { key: 'name', header: 'Name', render: (hp) => <code>{hp.name}</code> },
  {
    key: 'type',
    header: 'Type',
    render: (hp) => <Badge text={hp.type} variant='info' />,
  },
  {
    key: 'required',
    header: 'Required',
    render: (hp) =>
      hp.required ? <Badge text='Required' variant='warning' /> : <Badge text='Optional' variant='neutral' />,
  },
  {
    key: 'default',
    header: 'Default',
    render: (hp) => (hp.default !== null && hp.default !== undefined ? String(hp.default) : '—'),
  },
  {
    key: 'description',
    header: 'Description',
    render: (hp) => hp.description || '—',
  },
]

export default function ModelDetail() {
  const { model: initialModel } = useLoaderData() as { model: MLModelPublic }
  const { user } = useAuth()
  const { showSnackBar } = useSnackBar()

  const [model, setModel] = useState<MLModelPublic>(initialModel)
  const [editingSchema, setEditingSchema] = useState(false)
  const [draftRows, setDraftRows] = useState<HyperparamDraft[]>([])
  const [schemaError, setSchemaError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  const handleStartEdit = () => {
    setDraftRows(definitionsToDrafts(model.hyperparams_schema ?? []))
    setSchemaError(null)
    setEditingSchema(true)
  }

  const handleCancelEdit = () => {
    setEditingSchema(false)
    setSchemaError(null)
  }

  const handleSaveSchema = async (e: React.FormEvent) => {
    e.preventDefault()
    const { definitions, error } = draftsToDefinitions(draftRows)
    if (error) {
      setSchemaError(error)
      showSnackBar(error, 'error')
      return
    }
    setSchemaError(null)
    setSaving(true)
    try {
      const updated = await mlModelService.update(model.uuid, {
        hyperparams_schema: definitions,
      })
      setModel(updated)
      setEditingSchema(false)
      showSnackBar('Hyperparameters schema updated!', 'success')
    } catch {
      showSnackBar('Error updating hyperparameters schema.', 'error')
    } finally {
      setSaving(false)
    }
  }

  const schema = model.hyperparams_schema ?? []

  return (
    <div className='page container'>
      <PageHeader title={model.name} />

      <section className='detail-section'>
        <h2 className='detail-section__title'>Information</h2>
        <div className='detail-grid'>
          <div className='detail-field'>
            <div className='detail-field__label'>Family</div>
            <div className='detail-field__value'>{model.family || '—'}</div>
          </div>
          <div className='detail-field'>
            <div className='detail-field__label'>Implementation</div>
            <div className='detail-field__value'>{model.implementation || '—'}</div>
          </div>
          <div className='detail-field'>
            <div className='detail-field__label'>Paper</div>
            <div className='detail-field__value'>
              {model.paper_url && (
                <a href={model.paper_url} target='_blank' rel='noreferrer'>
                  {model.paper_url}
                </a>
              )}
              {!model.paper_url && '—'}
            </div>
          </div>
          <div className='detail-field'>
            <div className='detail-field__label'>Created</div>
            <div className='detail-field__value'>
              {new Date(model.created_at).toLocaleDateString()}
            </div>
          </div>
        </div>
      </section>

      <section className='detail-section'>
        <div className='detail-section__header'>
          <h2 className='detail-section__title'>Hyperparameters Schema</h2>
          {user && !editingSchema && (
            <button type='button' className='btn btn--outline btn--sm' onClick={handleStartEdit}>
              Edit Schema
            </button>
          )}
        </div>

        {editingSchema ? (
          <form className='form' onSubmit={handleSaveSchema}>
            <HyperparamSchemaEditor
              rows={draftRows}
              onChange={(rows) => {
                setDraftRows(rows)
                if (schemaError) setSchemaError(null)
              }}
              error={schemaError}
            />
            <div className='form__actions form__actions--inline'>
              <button type='submit' className='btn btn--primary btn--sm' disabled={saving}>
                {saving ? 'Saving...' : 'Save Schema'}
              </button>
              <button
                type='button'
                className='btn btn--outline btn--sm'
                onClick={handleCancelEdit}
                disabled={saving}
              >
                Cancel
              </button>
            </div>
          </form>
        ) : schema.length > 0 ? (
          <>
            <p className='field__hint' style={{ marginBottom: '1rem' }}>
              Parameters accepted by this algorithm. Specific values are configured per experiment in
              Submit Experiment.
            </p>
            <DataTable columns={schemaColumns} rows={schema} rowKey={(hp) => hp.name} />
          </>
        ) : (
          <p className='hp-section__empty'>
            No hyperparameters schema defined for this model yet.
          </p>
        )}
      </section>
    </div>
  )
}
