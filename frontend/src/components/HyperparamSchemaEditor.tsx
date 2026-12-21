import { useId } from 'react'
import type { HyperparamDefinition, HyperparamType } from '../models'

export interface HyperparamDraft {
  id: string
  name: string
  type: HyperparamType
  description: string
  defaultValue: string
  required: boolean
}

let draftCounter = 0

export function createEmptyHyperparamDraft(): HyperparamDraft {
  draftCounter += 1
  return {
    id: `hp-${draftCounter}`,
    name: '',
    type: 'float',
    description: '',
    defaultValue: '',
    required: false,
  }
}

export function definitionsToDrafts(schema: HyperparamDefinition[]): HyperparamDraft[] {
  return schema.map((item) => {
    draftCounter += 1
    return {
      id: `hp-${draftCounter}`,
      name: item.name,
      type: item.type,
      description: item.description ?? '',
      defaultValue: item.default === null || item.default === undefined ? '' : String(item.default),
      required: Boolean(item.required),
    }
  })
}

export function parseTypedValue(
  raw: string,
  type: HyperparamType,
  fieldLabel: string,
): { value?: number | string | boolean; error?: string } {
  const trimmed = raw.trim()
  if (trimmed === '') {
    return {}
  }
  if (type === 'int') {
    if (!/^-?\d+$/.test(trimmed)) {
      return { error: `'${fieldLabel}' must be an integer.` }
    }
    return { value: Number.parseInt(trimmed, 10) }
  }
  if (type === 'float') {
    const parsed = Number(trimmed)
    if (!Number.isFinite(parsed)) {
      return { error: `'${fieldLabel}' must be a valid number.` }
    }
    return { value: parsed }
  }
  if (type === 'bool') {
    if (trimmed === 'true') return { value: true }
    if (trimmed === 'false') return { value: false }
    return { error: `'${fieldLabel}' must be true or false.` }
  }
  return { value: trimmed }
}

export function draftsToDefinitions(drafts: HyperparamDraft[]): {
  definitions: HyperparamDefinition[]
  error?: string
} {
  const seen = new Set<string>()
  const definitions: HyperparamDefinition[] = []

  for (const row of drafts) {
    const cleanName = row.name.trim()
    const isCompletelyEmpty =
      cleanName === '' && row.description.trim() === '' && row.defaultValue.trim() === ''
    if (isCompletelyEmpty) {
      continue
    }
    if (cleanName === '') {
      return { definitions: [], error: 'Every hyperparameter row must have a name.' }
    }
    if (seen.has(cleanName)) {
      return { definitions: [], error: `Duplicate hyperparameter name: '${cleanName}'.` }
    }
    seen.add(cleanName)

    const parsedDefault = parseTypedValue(row.defaultValue, row.type, `${cleanName} default`)
    if (parsedDefault.error) {
      return { definitions: [], error: parsedDefault.error }
    }

    definitions.push({
      name: cleanName,
      type: row.type,
      description: row.description.trim() || null,
      default: parsedDefault.value ?? null,
      required: row.required,
    })
  }

  return { definitions }
}

type Props = {
  rows: HyperparamDraft[]
  onChange: (rows: HyperparamDraft[]) => void
  legend?: string
  helperText?: string
  error?: string | null
}

export default function HyperparamSchemaEditor({
  rows,
  onChange,
  legend = 'Hyperparameters Schema',
  helperText = 'Define the hyperparameter names and types accepted by this model. Run-specific values are set when submitting an experiment.',
  error,
}: Props) {
  const baseId = useId()

  const handleUpdate = (id: string, patch: Partial<HyperparamDraft>) => {
    onChange(
      rows.map((row) => {
        if (row.id !== id) return row
        const updated = { ...row, ...patch }
        if (patch.type && patch.type !== row.type) {
          updated.defaultValue = ''
        }
        return updated
      }),
    )
  }

  const handleAdd = () => {
    onChange([...rows, createEmptyHyperparamDraft()])
  }

  const handleRemove = (id: string) => {
    onChange(rows.filter((row) => row.id !== id))
  }

  return (
    <fieldset className='hp-section'>
      <div className='hp-section__header'>
        <legend className='hp-section__legend'>{legend}</legend>
        <button type='button' className='btn btn--outline btn--sm' onClick={handleAdd}>
          + Add Hyperparameter
        </button>
      </div>

      {helperText && <p className='field__hint'>{helperText}</p>}

      {error && (
        <p className='field__error' role='alert'>
          {error}
        </p>
      )}

      {rows.length === 0 ? (
        <p className='hp-section__empty'>
          No hyperparameters defined yet. Click &ldquo;+ Add Hyperparameter&rdquo; to declare one.
        </p>
      ) : (
        <div className='hp-list'>
          {rows.map((row, index) => {
            const nameId = `${baseId}-name-${index}`
            const typeId = `${baseId}-type-${index}`
            const defaultId = `${baseId}-default-${index}`
            const descId = `${baseId}-desc-${index}`
            const reqId = `${baseId}-req-${index}`

            return (
              <div key={row.id} className='hp-row'>
                <div className='hp-row__grid'>
                  <div className='field'>
                    <label className='field__label' htmlFor={nameId}>
                      Name
                    </label>
                    <input
                      id={nameId}
                      name={`hp_name_${index}`}
                      className='field__input'
                      placeholder='e.g. learning_rate'
                      autoCorrect='off'
                      autoCapitalize='none'
                      spellCheck={false}
                      value={row.name}
                      onChange={(e) => handleUpdate(row.id, { name: e.target.value })}
                    />
                  </div>

                  <div className='field'>
                    <label className='field__label' htmlFor={typeId}>
                      Type
                    </label>
                    <select
                      id={typeId}
                      name={`hp_type_${index}`}
                      className='field__input'
                      value={row.type}
                      onChange={(e) =>
                        handleUpdate(row.id, { type: e.target.value as HyperparamType })
                      }
                    >
                      <option value='int'>int</option>
                      <option value='float'>float</option>
                      <option value='string'>string</option>
                      <option value='bool'>bool</option>
                    </select>
                  </div>

                  <div className='field'>
                    <label className='field__label' htmlFor={defaultId}>
                      Default (optional)
                    </label>
                    {row.type === 'bool' ? (
                      <select
                        id={defaultId}
                        name={`hp_default_${index}`}
                        className='field__input'
                        value={row.defaultValue}
                        onChange={(e) => handleUpdate(row.id, { defaultValue: e.target.value })}
                      >
                        <option value=''>None</option>
                        <option value='true'>true</option>
                        <option value='false'>false</option>
                      </select>
                    ) : (
                      <input
                        id={defaultId}
                        name={`hp_default_${index}`}
                        type={row.type === 'int' || row.type === 'float' ? 'number' : 'text'}
                        step={row.type === 'int' ? '1' : row.type === 'float' ? 'any' : undefined}
                        inputMode={
                          row.type === 'int'
                            ? 'numeric'
                            : row.type === 'float'
                              ? 'decimal'
                              : undefined
                        }
                        className='field__input'
                        placeholder='No default'
                        value={row.defaultValue}
                        onChange={(e) => handleUpdate(row.id, { defaultValue: e.target.value })}
                      />
                    )}
                  </div>
                </div>

                <div className='hp-row__footer'>
                  <div className='field hp-row__desc'>
                    <label className='field__label' htmlFor={descId}>
                      Description (optional)
                    </label>
                    <input
                      id={descId}
                      name={`hp_desc_${index}`}
                      className='field__input'
                      placeholder='Short explanation shown in Submit Experiment'
                      value={row.description}
                      onChange={(e) => handleUpdate(row.id, { description: e.target.value })}
                    />
                  </div>

                  <div className='hp-row__controls'>
                    <label className='field__checkbox' htmlFor={reqId}>
                      <input
                        id={reqId}
                        type='checkbox'
                        checked={row.required}
                        onChange={(e) => handleUpdate(row.id, { required: e.target.checked })}
                      />
                      <span>Required</span>
                    </label>

                    <button
                      type='button'
                      className='btn btn--ghost btn--sm'
                      onClick={() => handleRemove(row.id)}
                    >
                      Remove
                    </button>
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      )}
    </fieldset>
  )
}
