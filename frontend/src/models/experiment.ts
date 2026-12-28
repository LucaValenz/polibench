export type Status = 'queued' | 'running' | 'finished' | 'failed'

export interface CodeInfo {
  git_commit: string | null
  repo_url: string | null
  docker_image: string | null
}

export interface Artifacts {
  logs_url: string | null
  model_path: string | null
  predictions_path: string | null
}

export interface ElliotEvaluationInfo {
  metrics: string[]
  cutoffs: number[]
  relevance_threshold: number
  split: string
  recs_filename: string | null
  train_filename: string | null
  test_filename: string | null
  duration_seconds: number | null
  error_message: string | null
  log_tail: string | null
}

export interface ElliotSupportedMetric {
  elliot_name: string
  polibench_base: string
  direction: 'max' | 'min'
  category: string
  cutoff_dependent: boolean
}

export interface ExperimentCreate {
  pipeline_uuid?: string
  dataset_version_uuid?: string
  dataset_uuid?: string
  model_uuid: string
  team_uuid?: string | null
  run_name?: string | null
  seed?: number | null
  notes?: string | null
  training_config?: Record<string, unknown> | null
  code?: CodeInfo | null
}

export interface ExperimentPublic {
  uuid: string
  dataset_uuid: string
  dataset_version_uuid: string
  pipeline_uuid: string | null
  model_uuid: string
  team_uuid: string | null
  submitted_by_user_uuid: string | null
  run_name: string | null
  status: Status
  seed: number | null
  notes: string | null
  training_config: Record<string, unknown> | null
  code: CodeInfo | null
  artifacts: Artifacts | null
  elliot_evaluation?: ElliotEvaluationInfo | null
  created_at: string
  finished_at: string | null
}

export interface ExperimentSummary {
  uuid: string
  dataset_uuid: string
  dataset_version_uuid: string
  pipeline_uuid: string | null
  pipeline_code: string | null
  model_uuid: string
  model_name: string | null
  run_name: string | null
  status: Status
  created_at: string
}
