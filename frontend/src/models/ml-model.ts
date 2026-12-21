export type HyperparamType = 'int' | 'float' | 'string' | 'bool'

export interface HyperparamDefinition {
  name: string
  type: HyperparamType
  description?: string | null
  default?: number | string | boolean | null
  required?: boolean
}

export interface MLModelSummary {
  uuid: string
  name: string
  family: string | null
  paper_url: string | null
  hyperparams_count: number
}

export interface MLModelPublic {
  uuid: string
  name: string
  family: string | null
  paper_url: string | null
  implementation: string | null
  hyperparams_schema: HyperparamDefinition[]
  created_by_user_uuid: string | null
  created_at: string
}

export interface MLModelCreate {
  name: string
  family?: string
  paper_url?: string
  implementation?: string
  hyperparams_schema?: HyperparamDefinition[]
}

export interface MLModelUpdate {
  family?: string | null
  paper_url?: string | null
  implementation?: string | null
  hyperparams_schema?: HyperparamDefinition[]
}
